"""B-Human's K1 kick rewards (IsaacGymRL envs/t1_ball.py, Apache-2.0), ported to mjlab.

Each function is the ``_reward_<name>`` of the same name in t1_ball.py. Walking terms
that are the same as the walk's are taken from k1_walk.rewards (see env_cfg.py);
the ones here differ for the kick (base height target, foot distance, swing and
height rules) or are about the ball.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from k1_walk.gait import gait_term
from k1_walk.state import wrap

from k1_tasks.kick import ball as ball_model
from k1_tasks.kick.params import KICK
from k1_tasks.kick.state import kick_state, rotate_2d

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

BASE_HEIGHT_TARGET = 0.50
FEET_DISTANCE_REF = 0.192
FEET_HEIGHT_REF = 0.02


# Walking terms with the kick's values.


def base_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (kick_state(env).base_height - BASE_HEIGHT_TARGET).square()


def orientation(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Trunk tilt; double once the ball is kicked."""
    state = kick_state(env)
    tilt = state.robot.data.projected_gravity_b[:, :2].square().sum(dim=-1)
    return tilt * torch.where(state.kicked_counter > 0, 2.0, 1.0)


def feet_distance(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = kick_state(env)
    delta = state.feet_pos[:, 1] - state.feet_pos[:, 0]
    distance = (torch.cos(state.yaw) * delta[:, 1] - torch.sin(state.yaw) * delta[:, 0]).abs()
    return (FEET_DISTANCE_REF - distance).clamp(0.0, 0.1)


def feet_swing(env: ManagerBasedRlEnv) -> torch.Tensor:
    """A foot in the air in its swing phase, but not for more than ~7 steps in a row."""
    state = kick_state(env)
    contact = state.feet_contact
    left, right = gait_term(env).swinging()
    swinging = torch.stack((left & ~contact[:, 0], right & ~contact[:, 1]), dim=-1)
    state.feet_swing_counter = (state.feet_swing_counter + torch.where(swinging, 1.0, -0.2)).clamp(min=0.0)
    return (swinging & (state.feet_swing_counter < 7.1)).float().sum(dim=-1)


def feet_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Lift the swinging foot at least 2 cm above the other one."""
    state = kick_state(env)
    z = state.feet_pos[..., 2]
    left, right = gait_term(env).swinging()
    left_ok = torch.exp(-(z[:, 0] - z[:, 1] - FEET_HEIGHT_REF).clamp(max=0.0).square() / 0.0005)
    right_ok = torch.exp(-(z[:, 1] - z[:, 0] - FEET_HEIGHT_REF).clamp(max=0.0).square() / 0.0005)
    left_error = (~left).float() + left.float() * left_ok
    right_error = (~right).float() + right.float() * right_ok
    return 2.0 - left_error - right_error


# Ball terms.


def ball_kick_direction(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The ball rolls the requested way after the kick (computed in state.py)."""
    return kick_state(env).kick_direction_reward


def ball_kick_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The kick has the speed the requested distance needs (B-Human's ball model)."""
    state = kick_state(env)
    expected = math.sqrt(2.0) * torch.sqrt(ball_model.BALL_FRICTION * state.range)
    diff = expected - state.ball_speed_at_kick
    started = (state.kicked_counter > KICK.ball_kicked_start_counter).float()
    reward = torch.exp(-diff.square() / KICK.ball_velocity_range_sigma_scale) * started
    direction = state.kick_direction_reward
    return torch.where(direction < 0, direction * 0.1 * state.ball_speed_at_kick, reward * direction)


def ball_kick_velocity_strong(env: ManagerBasedRlEnv) -> torch.Tensor:
    """For strong requests: as fast as possible, in the right direction."""
    state = kick_state(env)
    direction = state.kick_direction_reward
    reward = state.ball_speed_at_kick * torch.where(direction < 0, direction * 0.1, direction)
    return reward * state.strong.float()


def _ball_in_robot(state) -> torch.Tensor:
    """The true ball position in the trunk's yaw frame."""
    return rotate_2d(state.ball_pos_w[:, :2] - state.robot.data.root_link_pos_w[:, :2], -state.yaw)


def _vision_cone(state) -> torch.Tensor:
    """1 when facing the ball, falling off to -1 behind (B-Human's ball_vision_cone)."""
    ball = _ball_in_robot(state)
    cone = torch.exp(-torch.atan2(ball[:, 1], ball[:, 0]).square() / KICK.ball_walk_vision_sigma)
    return (cone - 0.5) * 2.0


def walk_target(state) -> torch.Tensor:
    """B-Human's _helper_walk_target: where to walk, in the trunk's yaw frame.

    Next to the kick pose behind the ball, on the side of the ball the robot is on;
    while far from it and in front of the ball, a point beside the ball to walk around it.
    """
    p = KICK
    base_xy = state.robot.data.root_link_pos_w[:, :2]
    kick_pose = rotate_2d(state.kick_pose - base_xy, -state.yaw)
    extra = ((state.kick_pose_translation_ratio - 0.5) / 0.5).clamp(min=0.0) * (ball_model.RADIUS + 0.1)
    direction = state.direction_angle_current
    offset = torch.stack((-torch.sin(direction), torch.cos(direction)), dim=-1) * (p.kick_pose_y_off + extra).unsqueeze(-1)
    left_of_ball = (state.filtered_ball_pos[:, 1] < 0).unsqueeze(-1)
    target = torch.where(left_of_ball, kick_pose + offset, kick_pose - offset)

    global_direction = state.direction_ref + state.direction_angle * math.pi
    ball = rotate_2d(state.ball_pos_w[:, :2] - base_xy, -global_direction)
    ratio = torch.where(state.close_to_kick_pose < 1, 0.0, (-ball[:, 0] / 0.3).clamp(0.0, 1.0))
    side = (ball[:, 1].abs() / 0.3).clamp(0.0, 1.0)
    around_x = ball[:, 0] + side * -0.2 + torch.maximum(-ball[:, 0], 1.0 - side).clamp(0.0, 1.0) * 0.3
    around_y = ball[:, 1] + torch.where(state.filtered_ball_pos[:, 1] < 0, 1.0, -1.0) * p.ball_avoidance_range
    around = rotate_2d(rotate_2d(torch.stack((around_x, around_y), dim=-1), global_direction), -state.yaw)
    return target * (1.0 - ratio).unsqueeze(-1) + around * ratio.unsqueeze(-1)


def _walk_towards_target(state) -> torch.Tensor:
    target = walk_target(state)
    velocity = state.filtered_lin_vel
    diff = wrap(torch.atan2(target[:, 1], target[:, 0]) - torch.atan2(velocity[:, 1], velocity[:, 0]))
    reward = (torch.exp(-diff.square() / KICK.ball_walk_direction_sigma) - 0.5) * 2.0
    return torch.where(reward < 0, -1.0, reward)


def ball_walk_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Walk fast towards the walk target and turn towards the ball; slow near it.

    B-Human's _reward_ball_walk_speed, line by line. Their ``ball_vision_factor_scaling``
    clips with min 1 > max 0, which in torch always gives 0, so it is the constant 1 here.
    """
    p = KICK
    state = kick_state(env)
    allow_positive = torch.where(state.kick_direction_reward < 0, 0.0, 1.0)
    vx, vy = state.filtered_lin_vel[:, 0], state.filtered_lin_vel[:, 1]
    wz = state.filtered_ang_vel[:, 2]
    too_much_rotation = 1.0 - ((wz.abs() - 4.0) / 0.5).clamp(min=0.0)

    vision = _vision_cone(state)
    rotation_negative = torch.minimum(-(wz.abs() - 0.3).clamp(0.0, 1.0), vision.clamp(max=0.0))
    vision_scaling = 1.0
    rotation_sign = torch.where(wz * state.ball_rel[:, 1] >= 0.0, allow_positive * vision_scaling, rotation_negative)

    direction = _walk_towards_target(state)
    direction = direction * torch.where(direction < 0, (vision_scaling * 3.0 + 1.0) * p.negative_walk_speed_factor, 1.0)
    direction = torch.where(state.close_to_kick_pose < 1, direction.clamp(min=-1.0), direction * allow_positive)

    rotation = wz.abs() * rotation_sign
    rotation = rotation * torch.where(rotation < 0, 1.0, too_much_rotation)
    near = (state.close_to_kick_pose < 1.0) & (state.ball_rel.norm(dim=-1) < 0.6)
    ratio = torch.where(near, 0.0, 1.0)
    max_speed = p.clip_max_speed_near_ball * (1.0 - ratio) + 3.0 * ratio
    speed_x = torch.where(direction < 0, vx.abs(), vx.abs().clamp(max=max_speed))
    speed_y = torch.where(direction < 0, vy.abs(), vy.abs().clamp(max=max_speed))
    rotation = torch.where(rotation < 0, rotation, rotation.abs().clamp(max=3.0 * ((ratio - 0.5) * 2.0).clamp(min=0.0)))
    return torch.sqrt(speed_x.square() + speed_y.square()) * direction + rotation


def ball_walk_target_overshoot(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Switching the kicking side at the last moment, while the ball is slow and not kicked yet."""
    state = kick_state(env)
    slow = 1.0 - ((state.ball_speed - 0.3) / 0.7).clamp(0.0, 1.0)
    return (state.walk_target_overshoot.clamp(min=0.0) / 10.0) * slow * (state.kicked_counter == 0).float()


def ball_sole_yaw(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Kicking foot turned as asked (from stage 2 on, with target_sole_yaw_angle)."""
    state = kick_state(env)
    pose_factor = torch.where(state.allow_deviation, 1.0, state.inside_kick_pose_counter.square())
    return pose_factor * state.kick_sole_yaw_ratio * (state.kick_direction_reward > 0).float()

