"""The ball, the kick request and B-Human's kick bookkeeping, updated every step.

This follows B-Human's ``T1_Ball`` (IsaacGymRL envs/t1_ball.py, Apache-2.0):

* Each kick request is a direction (any, relative to where the robot faced when
  the request was made) and a distance (half of the requests "strong": 20 m, the
  others 0.5-20 m, mostly short). The ball lies 0.4-1.5 m away in any direction,
  or (half of the time) starts 0.6-1.5 m away and rolls.
* The policy sees the ball relative to the point between its soles, 0-2 steps
  late, and during a kick 20 % of the time frozen where the kick started (the
  real robot often loses the ball while kicking).
* A kick is registered when the ball is near a sole and speeds up because of it.
  20 steps after a kick the ball is placed again with a new request (20 % of the
  time it stays where it is). After the fourth kick the episode ends as a time-out.
* The "kick pose" bookkeeping (``ball_close_to_kick_pose``, ``inside_kick_pose_counter``,
  ``filtered_ball_pos``, ``ball_kick_pose``, ``ball_walk_target_overshoot``) is
  B-Human's, step by step, so the rewards in rewards.py can be theirs.

The walk's state (filtered velocities, feet, previous step's values, the 0.1 s
fall termination) comes from k1_walk.state.WalkState, with B-Human's kick values:
a fixed velocity filter and a trunk height limit of 0.3 m.

Not ported (B-Human turns them on only in the late training stages, see the
README): random ball resets and pushes during the approach, the heavy ball, the
odometry-based ball noise.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from k1_walk.state import WalkState, wrap
from mjlab.entity import Entity
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat

from k1_tasks.kick import ball as ball_model
from k1_tasks.kick.params import KICK

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

TERMINATE_HEIGHT = 0.30
FILTER_WEIGHT = 0.1
# B-Human K1_Ball.yaml feet_edge_pos (x, y) around the foot origin; the sole is 3 cm
# below it in booster_mjlab's model (B-Human: 3.8 cm).
FEET_EDGES = ((0.1185, 0.035), (0.1185, -0.035), (-0.0665, 0.035), (-0.0665, -0.035))
SOLE_Z = -0.03
KICK_REACH = ball_model.RADIUS + 0.01 + 0.04  # ball radius (+ its randomization range) + 4 cm
BALL_DELAY_STEPS = 3  # observed ball position is 0-2 steps old
FAR_AWAY = 50.0  # m, where stage 0 (walking only) puts the ball


def uniform_log(lower: float, upper: float, shape, device) -> torch.Tensor:
    """B-Human's "uniform_log" sampling: between lower and upper, mostly near lower."""
    scale = -torch.log(torch.rand(shape, device=device).clamp(0.0067, 0.37))
    return lower + (upper - lower) * torch.rand(shape, device=device) / scale


def rotate_2d(xy: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack((c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]), dim=-1)


class KickState(WalkState):
    """Termination term ``fallen`` of the kick task, and the shared state for its rewards."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.ball: Entity = env.scene[cfg.params["ball_name"]]
        n, dev = env.num_envs, env.device
        z = lambda *shape: torch.zeros(n, *shape, device=dev)
        b = lambda: torch.zeros(n, dtype=torch.bool, device=dev)
        self.edges = torch.tensor([(x, y, SOLE_Z) for x, y in FEET_EDGES], device=dev)

        # Kick request.
        self.strong, self.allow_deviation = b(), b()
        self.inaccurate = z()
        self.direction_ref = z()  # robot yaw when the request was made
        self.direction_angle = z()  # request direction relative to direction_ref, / pi
        self.direction_angle_current = z()  # request direction relative to the robot now
        self.range = z()
        self.end_target = z(2)
        self.request_age = torch.zeros(n, dtype=torch.long, device=dev)

        # Ball.
        self.ball_pos_w, self.ball_vel_w, self.last_ball_vel_w = z(3), z(3), z(3)
        self.ball_history = z(BALL_DELAY_STEPS, 3)
        self.ball_delay = torch.zeros(n, dtype=torch.long, device=dev)
        self.ball_rel, self.last_ball_rel, self.ball_vel_rel = z(2), z(2), z(2)
        self.origin = z(3)
        self.yaw = z()
        self.ball_speed, self.ball_speed_at_kick, self.ball_speed_before_kick = z(), z(), z()
        self.ball_pos_at_kick = z(3)
        self.ball_frozen = b()
        self.kicked_counter, self.still_counter = z(), z()
        self.feet_height_over_ground = z(2)
        self.sole_distance = z(2)

        # B-Human's kick pose bookkeeping.
        self.close_to_kick_pose = torch.ones(n, device=dev)
        self.inside_kick_pose_counter = z()
        self.filtered_ball_pos = z(2)
        self.kick_pose_translation_ratio = z()
        self.kick_pose = z(2)
        self.kick_leg_was_obvious = z()
        self.walk_target_overshoot = z()
        self.kick_sole_yaw_ratio = z()
        self.kick_direction_reward = z()
        self.feet_swing_counter = z(2)

        self.reset_ball, self.kicks_done = b(), b()
        self.ball_reset_counter = z()

    # Terms of the termination manager.

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self.ball_reset_counter[env_ids] = 0.0
        self.feet_swing_counter[env_ids] = 0.0
        self.reset_ball[env_ids] = False
        self.kicks_done[env_ids] = False

    def __call__(self, env: ManagerBasedRlEnv, **_) -> torch.Tensor:
        self._update(env)
        self._update_kick(env)
        self._check_ball_reset()
        self.kick_direction_reward = self._kick_direction()
        fallen = self.terminate_counter > round(0.1 / self.dt)
        fallen |= self.root_vel.square().sum(dim=-1) > 400.0
        self._log(env, fallen)
        return fallen

    # The walk's per-step state, with B-Human's kick values.

    def _update(self, env: ManagerBasedRlEnv) -> None:
        data = self.robot.data
        fresh = self.fresh.unsqueeze(-1)
        self.filtered_lin_vel = data.root_link_lin_vel_b * FILTER_WEIGHT + self.filtered_lin_vel * (1 - FILTER_WEIGHT)
        self.filtered_ang_vel = data.root_link_ang_vel_b * FILTER_WEIGHT + self.filtered_ang_vel * (1 - FILTER_WEIGHT)
        # The walk's direction match, for stage 0's tracking rewards (k1_walk/state.py).
        twist, lin_vel = self.command().twist, data.root_link_lin_vel_b
        tracking_ratio = torch.maximum(twist[:, 0].abs(), twist[:, 1].abs()).clamp(max=1.0)
        error = wrap(torch.atan2(lin_vel[:, 1], lin_vel[:, 0]) - torch.atan2(twist[:, 1], twist[:, 0]))
        self.walk_direction = tracking_ratio * torch.exp(-error.square() / 0.5) + (1.0 - tracking_ratio)

        found = env.scene[self.foot_contact_sensor].data.found
        self.last_feet_contact = self.feet_contact
        self.feet_contact = found > 0
        feet_pos = data.body_link_pos_w[:, self.foot_ids]
        self.last_feet_pos = torch.where(fresh.unsqueeze(-1), feet_pos, self.feet_pos)
        self.feet_pos = feet_pos
        self.feet_vel_filtered = data.body_link_lin_vel_w[:, self.foot_ids] * 0.3 + self.feet_vel_filtered * 0.7
        feet_quat = data.body_link_quat_w[:, self.foot_ids]
        roll, _, yaw = euler_xyz_from_quat(feet_quat.reshape(-1, 4))
        self.feet_roll = wrap(roll).reshape(-1, 2)
        self.feet_yaw = wrap(yaw).reshape(-1, 2)

        root_vel = data.root_link_vel_w
        self.last_root_vel = torch.where(fresh, root_vel, self.root_vel)
        self.root_vel = root_vel
        joint_vel = data.joint_vel[:, self.leg_ids]
        self.last_joint_vel = torch.where(fresh, joint_vel, self.joint_vel)
        self.joint_vel = joint_vel

        ground = data.site_pos_w[:, self.sole_ids, 2].min(dim=-1).values
        self.filtered_ground = torch.where(fresh.squeeze(-1), ground, self.filtered_ground * 0.8 + ground * 0.2)
        self.base_height = data.root_link_pos_w[:, 2] - self.filtered_ground
        self.collisions = (env.scene[self.collision_sensor].data.found > 0).sum(dim=-1).float()
        low = data.root_link_pos_w[:, 2] - ground < TERMINATE_HEIGHT
        self.terminate_counter += ((self.terminate_counter > 0) | low).long()

        # Sole corners: their height over the ground and their distance to the ball.
        edges = self._feet_edges(feet_pos, feet_quat)
        self.feet_height_over_ground = edges[..., 2].min(dim=-1).values
        self.ball_pos_w = self.ball.data.root_link_pos_w.clone()
        self.ball_vel_w = self.ball.data.root_link_lin_vel_w.clone()
        self.last_ball_vel_w = torch.where(fresh, self.ball_vel_w, self.last_ball_vel_w)
        self.sole_distance = (edges[..., :2] - self.ball_pos_w[:, None, None, :2]).norm(dim=-1).min(dim=-1).values
        self.ball_history = torch.cat((self.ball_history[:, 1:], self.ball_pos_w.unsqueeze(1)), dim=1)
        self.yaw = euler_xyz_from_quat(data.root_link_quat_w)[2]
        self.origin = data.site_pos_w[:, self.sole_ids].mean(dim=1)
        self.fresh[:] = False

    def _feet_edges(self, feet_pos: torch.Tensor, feet_quat: torch.Tensor) -> torch.Tensor:
        from mjlab.utils.lab_api.math import quat_apply

        n = feet_pos.shape[0]
        edges = self.edges.expand(n, 2, -1, -1)
        quat = feet_quat.unsqueeze(2).expand(-1, -1, edges.shape[2], -1)
        return feet_pos.unsqueeze(2) + quat_apply(quat.reshape(-1, 4), edges.reshape(-1, 3)).reshape(edges.shape)

    # B-Human's _update_kick_tensors.

    def _update_kick(self, env: ManagerBasedRlEnv) -> None:
        p, dt, step = KICK, self.dt, env.episode_length_buf
        self.request_age += 1
        l_dis, r_dis = self.sole_distance[:, 0], self.sole_distance[:, 1]
        min_distance = torch.minimum(l_dis, r_dis)
        ball_acc = (self.ball_vel_w[:, :2] - self.last_ball_vel_w[:, :2]).norm(dim=-1)

        # 1) Was the ball kicked? With the sole that is closer to it.
        right = (l_dis >= r_dis).long()
        rows = torch.arange(len(right), device=right.device)
        sole_move = self.feet_pos[rows, right, :2] - self.last_feet_pos[rows, right, :2]
        sole_to_ball = self.ball_pos_w[:, :2] - self.feet_pos[rows, right, :2]
        move_dir = torch.atan2(sole_move[:, 1], sole_move[:, 0])
        to_ball_dir = torch.atan2(sole_to_ball[:, 1], sole_to_ball[:, 0])
        towards = wrap(move_dir - to_ball_dir).abs() < math.pi / 2
        lifted = self.feet_height_over_ground[rows, right] > 0.003
        allow = (towards & (step > 5) & (sole_move.norm(dim=-1) / dt > 0.1) & lifted) | (step > 50)
        still_kick = (self.still_counter > 10) & (ball_acc > 0.01)
        moved_kick = (ball_acc > 0.1) & allow
        kicked = (still_kick | moved_kick) & (min_distance < KICK_REACH)
        self.kicked_counter += ((self.kicked_counter > 0) | kicked).float()
        self.ball_pos_at_kick = torch.where((self.kicked_counter == 0).unsqueeze(-1), self.ball_pos_w, self.ball_pos_at_kick)

        # 2) What the robot sees: the ball 0-2 steps late, relative to the sole midpoint,
        # sometimes frozen during a kick.
        self.ball_speed = self.ball_vel_w.norm(dim=-1)
        starting = self.kicked_counter == 1
        self.ball_frozen |= starting & (torch.rand_like(self.yaw) < p.ball_freeze_at_kick)
        delayed = self.ball_history[rows, BALL_DELAY_STEPS - 1 - self.ball_delay]
        seen = torch.where(self.ball_frozen.unsqueeze(-1), self.ball_pos_at_kick, delayed)
        self.last_ball_rel = self.ball_rel
        self.ball_rel = rotate_2d(seen[:, :2] - self.origin[:, :2], -self.yaw)
        self.ball_vel_rel = rotate_2d(self.ball_vel_w[:, :2], -self.yaw)

        # 3) The request follows the ball while it rolls: direction and distance to the target.
        to_target = self.end_target - self.ball_pos_w[:, :2]
        global_direction = torch.atan2(to_target[:, 1], to_target[:, 0])
        self.direction_angle = wrap(global_direction - self.direction_ref) / math.pi
        self.range = to_target.norm(dim=-1).clamp(max=p.strong_range)
        self.direction_angle_current = wrap(self.direction_angle * math.pi - (self.yaw - self.direction_ref))

        # 4) Bookkeeping around the kick, and slowing down fast balls before it.
        ball_distance = self.ball_rel.norm(dim=-1)
        kicked_once = self.kicked_counter > 0
        self.still_counter = torch.where(
            kicked_once, self.still_counter, torch.where(self.ball_speed < 1e-4, self.still_counter + 1, 0.0)
        )
        self.ball_speed_at_kick = torch.where(
            self.kicked_counter <= 1, self.ball_speed, torch.maximum(self.ball_speed_at_kick, self.ball_speed)
        )
        self.ball_speed_before_kick = torch.where(kicked_once, self.ball_speed_before_kick, self.ball_speed)
        slow = ~kicked_once & (self.ball_speed > 1.5)
        if slow.any():
            factor = (0.97 - 0.2 * (ball_distance - 2.0).clamp(min=0.0)).clamp(min=0.0)
            ids = slow.nonzero(as_tuple=False).squeeze(-1)
            vel = self.ball.data.root_link_vel_w[ids].clone()
            vel[:, :3] *= factor[ids].unsqueeze(-1)
            self.ball.write_root_link_velocity_to_sim(vel, env_ids=ids)

        # 5) The ball in a frame turned towards the request.
        direction = self.direction_angle_current
        rotation_ratio = ((direction.abs() - p.ball_rotation_offset) / 0.4).clamp(0.0, 1.0)
        in_kick_angle = rotate_2d(self.ball_rel, -direction)

        # 6) Which leg is about to kick; switching sides at the last moment is "overshooting".
        old_obvious = self.kick_leg_was_obvious
        obvious = ((self.kick_leg_was_obvious * in_kick_angle[:, 1] > 0) | (in_kick_angle[:, 1].abs() > 0.05)).float()
        self.kick_leg_was_obvious = obvious * torch.sign(in_kick_angle[:, 1])
        switched = (old_obvious != self.kick_leg_was_obvious) & (self.kick_leg_was_obvious == 0) & (step > 25)
        self.walk_target_overshoot = torch.where(switched, 10.0, self.walk_target_overshoot - 1.0)

        # 7) How close the robot is to a pose from which it can kick (-1 there, 1 far away).
        y_ratio = ((in_kick_angle[:, 1].abs() - 2.0 * p.kick_pose_y_off) / (2.0 * ball_model.RADIUS)).clamp(0.0, 1.0)
        self.kick_pose_translation_ratio = (
            (torch.atan2(in_kick_angle[:, 1], in_kick_angle[:, 0]).abs() - 0.3) / 1.2
        ).clamp(0.0, 1.0)
        distance_ratio = ((ball_distance - p.ball_distance_offset) / 0.4).clamp(0.0, 1.0)
        far = torch.maximum(torch.maximum(distance_ratio, rotation_ratio), self.kick_pose_translation_ratio)
        min_ratio = torch.maximum(y_ratio, far)
        self.close_to_kick_pose = torch.clamp(
            -1.0 + 2.0 * min_ratio, self.close_to_kick_pose - 2.0 * dt, self.close_to_kick_pose + 2.0 * dt
        )
        increase = torch.where(kicked_once, 0.0, p.kick_pose_increase_value)
        inside = (self.close_to_kick_pose < 1.0) | (self.kicked_counter > 1)
        self.inside_kick_pose_counter = torch.where(inside, (self.inside_kick_pose_counter + increase).clamp(max=1.0), 0.0)
        lowpass = torch.where(min_ratio == 1.0, 0.9, 0.2).unsqueeze(-1)
        self.filtered_ball_pos = (1.0 - lowpass) * self.filtered_ball_pos + lowpass * in_kick_angle
        back = p.kick_pose_x[0] + (p.kick_pose_x[1] - p.kick_pose_x[0]) * self.close_to_kick_pose.clamp(min=0.0)
        heading = torch.stack((torch.cos(global_direction), torch.sin(global_direction)), dim=-1)
        self.kick_pose = self.ball_pos_w[:, :2] + heading * back.unsqueeze(-1)

        # 8) Sole yaw of the kicking foot relative to the request.
        left_closer = l_dis < r_dis
        target_yaw = torch.where(left_closer, 1.0, -1.0) * p.target_sole_yaw_angle
        sole_yaw = torch.where(left_closer, self.feet_yaw[:, 0], self.feet_yaw[:, 1])
        diff = wrap(target_yaw - (sole_yaw - global_direction))
        ratio = torch.exp(-diff.square() / p.target_sole_yaw_sigma)
        self.kick_sole_yaw_ratio = torch.where(
            self.kicked_counter <= 1, ratio, torch.minimum(ratio, self.kick_sole_yaw_ratio)
        )
        self.last_ball_vel_w = self.ball_vel_w

    def _check_ball_reset(self) -> None:
        """A new ball (and request) 20 steps after a kick; the episode ends after the fourth."""
        self.reset_ball = self.kicked_counter >= KICK.time_after_kick
        self.ball_reset_counter += self.reset_ball.float()
        self.kicks_done = (self.ball_reset_counter > KICK.episode_number_of_kicks) & self.reset_ball

    def _kick_direction(self) -> torch.Tensor:
        """B-Human's _helper_ball_kick_direction: is the ball rolling the requested way?"""
        p = KICK
        since = self.kicked_counter - p.ball_kicked_start_counter
        clip_factor = (since <= p.ball_kicked_clipped_counter).float()
        time_ratio = 1.0 - (since / p.ball_kicked_max_counter).clamp(0.0, 1.0)
        kicked = (self.kicked_counter > 0).float()
        angle = wrap(self.direction_angle_current - torch.atan2(self.ball_vel_rel[:, 1], self.ball_vel_rel[:, 0]))
        sigma = torch.where(self.inaccurate > 0.5, p.kick_direction_sigma_just_hit, p.kick_direction_sigma_range)
        pose_factor = torch.where(self.allow_deviation, 1.0, self.inside_kick_pose_counter.square())
        sole_factor = torch.where(self.allow_deviation, 1.0, self.kick_sole_yaw_ratio * 0.5 + 0.5)
        if p.disable_sole_yaw_direction_penalty:
            sole_factor = torch.ones_like(sole_factor)
        reward = (torch.exp(-angle.square() / sigma) - 0.5) * 2.0 * kicked * time_ratio * clip_factor
        lo, hi = p.base_height_scaling
        height_ratio = ((self.base_height - lo) / (hi - lo)).clamp(0.0, 1.0)
        rolling_scale = 1.0 - 0.9 * self.ball_speed_before_kick.clamp(max=2.0) / 2.0
        fresh_scale = 0.1 + 0.9 * ((self.request_age - 0.25 / self.dt) / (0.5 / self.dt)).clamp(0.0, 1.0)
        negative = reward * p.kick_direction_negative_factor * rolling_scale * fresh_scale
        positive = reward * height_ratio * pose_factor * sole_factor
        return torch.where(reward < 0, negative, positive)

    def _log(self, env: ManagerBasedRlEnv, fallen: torch.Tensor) -> None:
        log = env.extras.setdefault("log", {})
        log["Metrics/falls_per_s"] = fallen.float().mean() / self.dt
        kicked = self.kicked_counter == KICK.time_after_kick
        if kicked.any():
            log["Metrics/kick_direction_error"] = (
                wrap(self.direction_angle_current - torch.atan2(self.ball_vel_rel[:, 1], self.ball_vel_rel[:, 0]))
                .abs()[kicked]
                .mean()
            )
            expected = torch.sqrt(2.0 * ball_model.BALL_FRICTION * self.range)
            log["Metrics/kick_speed_error"] = (self.ball_speed_at_kick - expected).abs()[kicked].mean()
        log["Metrics/kicks_per_s"] = kicked.float().mean() / self.dt

    # Ball and request resets.

    def new_ball(self, env_ids: torch.Tensor, place: bool) -> None:
        """B-Human's _reset_ball_idx: new request; with ``place`` (or 80 %) a new ball too."""
        if len(env_ids) == 0:
            return
        p, n, dev = KICK, len(env_ids), self.env.device
        self.strong[env_ids] = torch.rand(n, device=dev) < 0.5
        self.inaccurate[env_ids] = 0.0 if p.disable_extra_deviation_flag else (torch.rand(n, device=dev) < 0.3).float()
        self.allow_deviation[env_ids] = False if p.disable_deviation_flag else torch.rand(n, device=dev) < 0.5
        for t in (self.kicked_counter, self.still_counter, self.inside_kick_pose_counter, self.ball_speed_before_kick):
            t[env_ids] = 0.0
        self.close_to_kick_pose[env_ids] = 1.0
        self.walk_target_overshoot[env_ids] = 0.0
        self.kick_leg_was_obvious[env_ids] = 0.0
        self.kick_sole_yaw_ratio[env_ids] = 0.0
        self.ball_frozen[env_ids] = False
        self.ball_delay[env_ids] = torch.randint(0, BALL_DELAY_STEPS, (n,), device=dev)

        if not place:
            place_ids = env_ids[torch.rand(n, device=dev) > p.keep_old_ball_when_reset]
        else:
            place_ids = env_ids
        ball_xy = self.ball.data.root_link_pos_w[env_ids, :2].clone()
        if len(place_ids) > 0:
            placed = self._place_ball(place_ids)
            mask = torch.isin(env_ids, place_ids)
            ball_xy[mask] = placed[:, :2]
        self._new_request(env_ids, ball_xy)

    def _place_ball(self, env_ids: torch.Tensor) -> torch.Tensor:
        p, n, dev = KICK, len(env_ids), self.env.device
        data = self.robot.data
        robot_xy = data.root_link_pos_w[env_ids, :2]
        yaw = euler_xyz_from_quat(data.root_link_quat_w[env_ids])[2]
        rolling = torch.rand(n, device=dev) < 0.5
        lo = torch.where(rolling, p.init_ball_pos_far_x[0], p.init_ball_pos_x[0])
        distance = torch.where(
            rolling, uniform_log(*p.init_ball_pos_far_x, n, dev), uniform_log(*p.init_ball_pos_x, n, dev)
        )
        close = torch.rand(n, device=dev) < p.force_ball_close
        distance = torch.where(close, lo, distance)
        if p.walk_only:
            distance = torch.full((n,), FAR_AWAY, device=dev)  # stage 0: out of the way
            rolling = close = torch.zeros(n, dtype=torch.bool, device=dev)
        angle = torch.randint(-180, 180, (n,), device=dev).float() / 180.0 * math.pi
        rel = torch.stack((distance * torch.cos(angle), distance * torch.sin(angle)), dim=-1)
        xy = robot_xy + rotate_2d(rel, yaw)
        pos = torch.cat((xy, torch.full((n, 1), ball_model.RADIUS + 0.02, device=dev)), dim=-1)

        # Rolling balls: B-Human's velocity sampling (both world components 0-7.5 m/s,
        # mostly slow); 5 % roll straight at the robot. Balls placed close lie still.
        vel = torch.zeros(n, 6, device=dev)
        vel[:, :2] = uniform_log(*p.init_ball_vel, (n, 2), dev) * (rolling & ~close).unsqueeze(-1)
        at_robot = rolling & ~close & (torch.rand(n, device=dev) < 0.05)
        to_robot = robot_xy - xy
        to_robot = to_robot / to_robot.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        vel[:, :2] = torch.where(at_robot.unsqueeze(-1), to_robot * vel[:, :2].norm(dim=-1, keepdim=True), vel[:, :2])

        quat = torch.zeros(n, 4, device=dev)
        quat[:, 0] = 1.0
        self.ball.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=env_ids)
        self.ball.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
        self.ball_history[env_ids] = pos.unsqueeze(1)
        self.ball_pos_w[env_ids] = pos
        self.ball_vel_w[env_ids] = vel[:, :3]
        self.last_ball_vel_w[env_ids] = vel[:, :3]
        return pos

    def _new_request(self, env_ids: torch.Tensor, ball_xy: torch.Tensor) -> None:
        """B-Human's _resample_kick_ball: a new direction and distance."""
        p, n, dev = KICK, len(env_ids), self.env.device
        yaw = euler_xyz_from_quat(self.robot.data.root_link_quat_w[env_ids])[2]
        self.direction_ref[env_ids] = yaw
        self.direction_angle[env_ids] = 2.0 * torch.rand(n, device=dev) - 1.0
        self.direction_angle_current[env_ids] = wrap(self.direction_angle[env_ids] * math.pi)
        distance = torch.where(self.strong[env_ids], p.strong_range, uniform_log(*p.normal_range, n, dev))
        self.range[env_ids] = distance
        direction = yaw + self.direction_angle[env_ids] * math.pi
        heading = torch.stack((torch.cos(direction), torch.sin(direction)), dim=-1)
        self.end_target[env_ids] = ball_xy + heading * distance.unsqueeze(-1)
        self.kick_pose[env_ids] = ball_xy - 0.35 * heading
        self.request_age[env_ids] = 0
        # The ball relative to the robot, in the request's frame.
        origin = self.robot.data.site_pos_w[env_ids][:, self.sole_ids].mean(dim=1)
        rel = rotate_2d(ball_xy - origin[:, :2], -yaw)
        self.ball_rel[env_ids] = rel
        self.last_ball_rel[env_ids] = rel
        self.ball_vel_rel[env_ids] = rotate_2d(self.ball_vel_w[env_ids, :2], -yaw)
        self.filtered_ball_pos[env_ids] = rotate_2d(rel, -self.direction_angle_current[env_ids])


def kick_state(env: ManagerBasedRlEnv, name: str = "fallen") -> KickState:
    func = env.termination_manager.get_term_cfg(name).func
    assert isinstance(func, KickState)
    return func


# Event and termination terms.


def reset_ball(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    """Reset event: a ball and a request for a new episode (after the robot's reset)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    # The robot was just placed: refresh positions before reading them.
    env.scene.write_data_to_sim(env_ids=env_ids)
    env.sim.forward()
    kick_state(env).new_ball(env_ids, place=True)


def respawn_ball(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    """Step event: a new ball and request 20 steps after each kick."""
    state = kick_state(env)
    ids = state.reset_ball.nonzero(as_tuple=False).squeeze(-1)
    state.new_ball(ids, place=False)


def kicks_done(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Time-out after the fourth kick."""
    return kick_state(env).kicks_done
