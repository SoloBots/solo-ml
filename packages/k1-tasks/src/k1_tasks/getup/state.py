"""The get-up motion the robot is asked to follow, B-Human's fall check, and the reset.

This follows B-Human's ``T1_Stand_Up`` (IsaacGymRL envs/t1_stand_up.py, Apache-2.0):

* Every episode starts in one of the keyframes of the front or back motion (20 %
  in the first one, lying flat), with the torso tilted as that keyframe says plus
  noise, a random heading, and the trunk lifted so that the lowest body is 12 cm
  above the ground. The robot then drops onto the ground.
* The reference moves through the keyframes at 1.5-2x the tables' speed (a new
  speed every 3-10 s). The policy sees how far along it is (``progress``).
* A fall is a torso roll or pitch more than 0.75 rad away from the reference after
  the first 0.5 s. The episode ends 0.1 s after a fall, 0.1 s after the motion
  reached 150 % of its length (it had time to stand still), or after 10 s.

mjlab checks terminations right after physics and before rewards, so this
termination term is also where the per-step state is kept up to date. Rewards and
observations read it with ``getup_state(env)``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from k1_tasks.getup.keyframes import MotionTables

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# B-Human K1_Stand_Up.yaml.
SPEED_RANGE = (1.5, 2.0)  # commands.gait_frequency
SPEED_RESAMPLE_S = (3.0, 10.0)  # commands.resampling_time_s
SPAWN_HEIGHT_OFFSET = 0.12
START_AT_FIRST_KEYFRAME = 0.2
INIT_JOINT_NOISE = 0.05  # randomization.init_dof_pos (gaussian std)
INIT_TORSO_NOISE = 0.1  # noise.initial_torso (gaussian std)
INIT_XY_RANGE = 1.0  # randomization.init_base_pos_xy
FALL_TORSO_THRESHOLD = 0.75
FALL_GRACE_S = 0.5
DONE_PROGRESS = 1.5
TERMINATE_TIME = 0.1
TERMINATE_VEL = 500.0  # |root velocity (lin + ang)|^2
FILTER_WEIGHT = 0.3  # normalization.filter_weight
NUM_REFERENCE = 24  # reference joints (22) and torso roll, pitch


class GetUpState:
    """Termination term ``fallen``: the motion reference, fall detection and reward state."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
        params = cfg.params
        self.env = env
        self.robot: Entity = env.scene[params["asset_name"]]
        self.foot_contact_sensor: str = params["foot_contact_sensor"]
        self.collision_sensor: str = params["collision_sensor"]
        self.sides: tuple[str, ...] = tuple(params["sides"])
        self.dt = env.step_dt
        dev, n = env.device, env.num_envs
        self.joint_ids = torch.tensor(
            self.robot.find_joints(params["joint_names"], preserve_order=True)[0], device=dev
        )
        self.foot_ids = torch.tensor(
            self.robot.find_bodies(params["foot_bodies"], preserve_order=True)[0], device=dev
        )
        self.sole_ids = torch.tensor(
            self.robot.find_sites(params["sole_sites"], preserve_order=True)[0], device=dev
        )
        self.motion = MotionTables(self.sides, dev)
        nj = len(self.joint_ids)

        # The motion: which table, which keyframe, time within it.
        self.side = torch.zeros(n, dtype=torch.long, device=dev)
        self.keyframe = torch.zeros(n, dtype=torch.long, device=dev)
        self.timer = torch.zeros(n, device=dev)
        self.execution_time = torch.zeros(n, device=dev)
        self.speed = torch.full((n,), SPEED_RANGE[0], device=dev)
        self.speed_resample_step = torch.zeros(n, dtype=torch.long, device=dev)
        self.start_pose = torch.zeros(n, nj + 2, device=dev)
        self.start_height = torch.zeros(n, device=dev)
        self.target = torch.zeros(n, nj + 3, device=dev)
        """Reference: 22 joints, torso roll, torso pitch, minimum trunk height."""

        # Per-step state for rewards.
        self.torso_rot = torch.zeros(n, 2, device=dev)
        self.fall = torch.zeros(n, dtype=torch.bool, device=dev)
        self.terminate_counter = torch.zeros(n, dtype=torch.long, device=dev)
        self.filtered_lin_vel = torch.zeros(n, 3, device=dev)
        self.base_height = torch.zeros(n, device=dev)
        self.feet_contact = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.feet_pos = torch.zeros(n, 2, 3, device=dev)
        self.last_feet_pos = torch.zeros(n, 2, 3, device=dev)
        self.joint_vel = torch.zeros(n, nj, device=dev)
        self.last_joint_vel = torch.zeros(n, nj, device=dev)
        self.root_vel = torch.zeros(n, 6, device=dev)
        self.last_root_vel = torch.zeros(n, 6, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)

    # Motion reference.

    @property
    def progress(self) -> torch.Tensor:
        """How far along the motion is: 0 at the start, 1 when the last keyframe is reached."""
        return self.execution_time / self.motion.total_time[self.side]

    def _reference(self) -> torch.Tensor:
        idx = (self.side, self.keyframe)
        ratio = (self.timer / self.motion.time[idx]).clamp(0.0, 1.0)
        pose = self.start_pose + (self.motion.poses[idx] - self.start_pose) * ratio.unsqueeze(-1)
        height = self.start_height + (self.motion.min_height[idx] - self.start_height) * ratio
        return torch.cat((pose, height.unsqueeze(-1)), dim=-1)

    def start_motion(self, env_ids: torch.Tensor, side: torch.Tensor, keyframe: torch.Tensor) -> None:
        """Starts the motion at ``keyframe``: the robot is placed in that keyframe's pose."""
        self.side[env_ids] = side
        self.keyframe[env_ids] = keyframe
        self.timer[env_ids] = 0.0
        self.start_pose[env_ids] = self.motion.poses[side, keyframe]
        self.start_height[env_ids] = self.motion.min_height[side, keyframe]
        # B-Human: the time before this keyframe (its end time minus its own duration).
        self.execution_time[env_ids] = (
            self.motion.end_time[side, keyframe] - self.motion.time[side, keyframe]
        ).clamp(min=0.0)
        # Reset events run before mjlab clears episode_length_buf: count from 0.
        self._resample_speed(env_ids, from_start=True)
        self.target[env_ids] = self._reference()[env_ids]

    def _resample_speed(self, env_ids: torch.Tensor, from_start: bool = False) -> None:
        lo, hi = SPEED_RANGE
        self.speed[env_ids] = lo + (hi - lo) * torch.rand(len(env_ids), device=self.env.device)
        steps = torch.randint(
            int(SPEED_RESAMPLE_S[0] / self.dt), int(SPEED_RESAMPLE_S[1] / self.dt), (len(env_ids),), device=self.env.device
        )
        origin = 0 if from_start else self.env.episode_length_buf[env_ids]
        self.speed_resample_step[env_ids] = origin + steps

    def _advance(self) -> None:
        """B-Human's _update_keyframe_indizes and _get_current_ref_pos."""
        self.execution_time += self.dt * self.speed
        self.timer += self.dt * self.speed
        idx = (self.side, self.keyframe)
        step = (self.keyframe < self.motion.num_keyframes - 1) & (self.timer > self.motion.time[idx])
        if step.any():
            ids = step.nonzero(as_tuple=False).squeeze(-1)
            side, kf = self.side[ids], self.keyframe[ids]
            self.start_pose[ids] = self.motion.poses[side, kf]
            self.start_height[ids] = self.motion.min_height[side, kf]
            self.timer[ids] -= self.motion.time[side, kf]
            self.keyframe[ids] += 1
        self.timer = torch.minimum(self.timer, self.motion.time[self.side, self.keyframe])
        self.target = self._reference()

        resample = (self.env.episode_length_buf == self.speed_resample_step).nonzero(as_tuple=False).squeeze(-1)
        if len(resample) > 0:
            self._resample_speed(resample)

    # Termination term.

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        # The motion itself is set by the reset event (start_motion), which runs first.
        if env_ids is None:
            env_ids = slice(None)
        self.fall[env_ids] = False
        self.terminate_counter[env_ids] = 0
        self.filtered_lin_vel[env_ids] = 0.0
        self.fresh[env_ids] = True

    def __call__(self, env: ManagerBasedRlEnv, **_) -> torch.Tensor:
        self._advance()
        self._update(env)
        failed = self.fall | (self.progress >= DONE_PROGRESS)
        self.terminate_counter += ((self.terminate_counter > 0) | failed).long()
        done = self.terminate_counter > round(TERMINATE_TIME / self.dt)
        done |= self.root_vel.square().sum(dim=-1) > TERMINATE_VEL
        self._log(env)
        return done

    def _update(self, env: ManagerBasedRlEnv) -> None:
        data = self.robot.data
        fresh = self.fresh.unsqueeze(-1)

        # Torso roll and pitch from the gravity direction, as B-Human's _calc_torso_rot.
        g = data.projected_gravity_b
        self.torso_rot = torch.stack(
            (torch.atan2(g[:, 1], torch.sqrt(g[:, 0] ** 2 + g[:, 2] ** 2)), torch.atan2(g[:, 0], -g[:, 2])), dim=-1
        )
        late = env.episode_length_buf > round(FALL_GRACE_S / self.dt)
        off = (self.torso_rot - self.target[:, -3:-1]).abs() > FALL_TORSO_THRESHOLD
        self.fall |= off.any(dim=-1) & late

        lin_vel = data.root_link_lin_vel_b
        self.filtered_lin_vel = lin_vel * FILTER_WEIGHT + self.filtered_lin_vel * (1.0 - FILTER_WEIGHT)
        # Flat ground at z = 0 (B-Human subtracts the terrain height under the trunk).
        self.base_height = data.root_link_pos_w[:, 2]

        self.feet_contact = env.scene[self.foot_contact_sensor].data.found > 0
        feet_pos = data.body_link_pos_w[:, self.foot_ids]
        self.last_feet_pos = torch.where(fresh.unsqueeze(-1), feet_pos, self.feet_pos)
        self.feet_pos = feet_pos
        joint_vel = data.joint_vel[:, self.joint_ids]
        self.last_joint_vel = torch.where(fresh, joint_vel, self.joint_vel)
        self.joint_vel = joint_vel
        root_vel = data.root_link_vel_w
        self.last_root_vel = torch.where(fresh, root_vel, self.root_vel)
        self.root_vel = root_vel
        self.fresh[:] = False

    def _log(self, env: ManagerBasedRlEnv) -> None:
        log = env.extras.setdefault("log", {})
        log["Metrics/fall_rate"] = self.fall.float().mean()
        log["Metrics/progress"] = self.progress.clamp(max=DONE_PROGRESS).mean()
        standing = (self.progress >= 1.0) & ~self.fall
        log["Metrics/standing"] = standing.float().mean()


def getup_state(env: ManagerBasedRlEnv, name: str = "fallen") -> GetUpState:
    func = env.termination_manager.get_term_cfg(name).func
    assert isinstance(func, GetUpState)
    return func


# Reset event.


def reset_to_keyframe(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, asset_name: str = "robot") -> None:
    """B-Human's _reset_to_key_frame, _reset_dofs and _reset_root_states."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    state = getup_state(env)
    robot: Entity = env.scene[asset_name]
    n, dev = len(env_ids), env.device
    motion = state.motion

    side = torch.randint(0, len(state.sides), (n,), device=dev)
    keyframe = torch.randint(0, motion.num_keyframes, (n,), device=dev)
    keyframe = torch.where(torch.rand(n, device=dev) < START_AT_FIRST_KEYFRAME, 0, keyframe)
    state.start_motion(env_ids, side, keyframe)

    # Joints: the keyframe's pose plus noise, within the limits, standing still.
    pose = motion.poses[side, keyframe]
    joint_pos = robot.data.default_joint_pos[env_ids].clone()
    limits = robot.data.joint_pos_limits[env_ids][:, state.joint_ids]
    joint_pos[:, state.joint_ids] = (pose[:, :-2] + INIT_JOINT_NOISE * torch.randn_like(pose[:, :-2])).clamp(
        limits[..., 0], limits[..., 1]
    )
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)

    # Trunk: the keyframe's torso tilt plus noise, any heading, anywhere within 1 m.
    roll = pose[:, -2] + INIT_TORSO_NOISE * torch.randn(n, device=dev)
    pitch = pose[:, -1] + INIT_TORSO_NOISE * torch.randn(n, device=dev)
    yaw = 2.0 * math.pi * torch.rand(n, device=dev)
    quat = quat_from_euler_xyz(roll, pitch, yaw)
    xy = env.scene.env_origins[env_ids, :2] + (2.0 * torch.rand(n, 2, device=dev) - 1.0) * INIT_XY_RANGE
    pos = torch.cat((xy, torch.zeros(n, 1, device=dev)), dim=-1)
    robot.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)

    # Lift the robot so its lowest body is SPAWN_HEIGHT_OFFSET above the ground (B-Human
    # runs one physics step to get the body positions; forward kinematics is enough).
    env.scene.write_data_to_sim(env_ids=env_ids)
    env.sim.forward()
    min_z = robot.data.body_link_pos_w[env_ids, :, 2].min(dim=-1).values
    pos[:, 2] += torch.where(min_z < 0.0, -min_z, 0.0) + SPAWN_HEIGHT_OFFSET
    robot.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=env_ids)
