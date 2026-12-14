"""B-Human's K1 walk rewards (IsaacGymRL envs/t1.py, Apache-2.0), ported to mjlab.

Each function is the ``_reward_<name>`` of the same name in t1.py. The weights,
the same as B-Human's ``rewards.scales``, are set in env_cfg.py; like B-Human,
mjlab multiplies them by the step time (0.02 s). Shared state (filtered
velocities, foot contact, previous step's values) comes from state.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from k1_walk.gait import FREQUENCY_LIMIT, LEG_ACTION_LIMIT, gait_term
from k1_walk.state import base_yaw, walk_state, wrap

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# B-Human K1.yaml rewards.
TRACKING_SIGMA = (0.25, 0.25, 0.25)
TRACKING_SIGMA_STAND = 0.25
TRACKING_SIGMA_SPEED = (0.5, 2.0)
TRACKING_REWARD_SPEED = (0.5, 2.0)
TRACKING_REWARD_FACTOR = ((1.0, 1.33, 3.5), (1.0, 1.33, 2.0), (1.0, 1.33, 2.5))  # x, y, yaw
TRACKING_STAND_FACTOR = (1.33, 1.33, 0.5)
BASE_HEIGHT_TARGET = 0.52
SOFT_DOF_POS_LIMIT = 0.95
FEET_DISTANCE_REF = 0.192
FEET_HEIGHT_REF = 0.03


def _legs(env: ManagerBasedRlEnv):
    state = walk_state(env)
    return state, state.robot.data, state.leg_ids


def _leg_torques(env: ManagerBasedRlEnv) -> torch.Tensor:
    _, data, legs = _legs(env)
    return data.qfrc_actuator[:, legs]


def terminate(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (walk_state(env).terminate_counter > 0).float()


def tracking(env: ManagerBasedRlEnv, axis: int) -> torch.Tensor:
    """B-Human's tracking_lin_vel_x (axis 0), _y (1) and tracking_ang_vel (2)."""
    state = walk_state(env)
    command = state.command()
    twist, still = command.twist, command.still
    velocity = state.filtered_ang_vel[:, 2] if axis == 2 else state.filtered_lin_vel[:, axis]
    ts_s, ts, tr_s = TRACKING_SIGMA_SPEED, TRACKING_SIGMA, TRACKING_REWARD_SPEED
    factor = TRACKING_REWARD_FACTOR[axis]
    speed_norm = twist.norm(dim=-1)
    speed_axis = twist[:, axis].abs()
    # Tighter for small steps, looser for large ones.
    sigma = torch.where(
        speed_norm < ts_s[0],
        ts[0] + speed_norm / ts_s[0] * (ts[1] - ts[0]),
        ts[1] + ((speed_axis - ts_s[0]) / (ts_s[1] - ts_s[0])).clamp(0.0, 1.0) * (ts[2] - ts[1]),
    )
    scaling = torch.where(
        speed_norm < tr_s[0],
        factor[0] + (factor[1] - factor[0]) * speed_norm / tr_s[0],
        factor[1] + (factor[2] - factor[1]) * ((speed_norm - tr_s[0]) / (tr_s[1] - tr_s[0])).square().clamp(0.0, 1.0),
    )
    sigma = torch.where(still, TRACKING_SIGMA_STAND, sigma)
    if axis == 0:
        shift = 0.1 + 0.2 * twist[:, 0].abs().clamp(0.0, 1.0)
    else:
        shift = 0.1 + (twist[:, axis].abs() - 1.0).clamp(0.0, 1.0) * 0.2
    direction = (state.walk_direction - shift) / (1.0 - shift)
    reward = (torch.exp(-(twist[:, axis] - velocity).square() / sigma) - shift) / (1.0 - shift)
    moving = torch.where(reward < 0.0, scaling.clamp(min=1.0) + (1.0 - direction), scaling * direction)
    standing = scaling * TRACKING_STAND_FACTOR[axis]
    return reward * torch.where(still, standing, moving)


def base_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (walk_state(env).base_height - BASE_HEIGHT_TARGET).square()


def collision(env: ManagerBasedRlEnv) -> torch.Tensor:
    return walk_state(env).collisions


def lin_vel_z(env: ManagerBasedRlEnv) -> torch.Tensor:
    return walk_state(env).filtered_lin_vel[:, 2].square()


def ang_vel_xy(env: ManagerBasedRlEnv) -> torch.Tensor:
    return walk_state(env).robot.data.root_link_ang_vel_b[:, :2].square().sum(dim=-1)


def orientation(env: ManagerBasedRlEnv) -> torch.Tensor:
    return walk_state(env).robot.data.projected_gravity_b[:, :2].square().sum(dim=-1)


def torques(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _leg_torques(env).square().sum(dim=-1)


def dof_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    return walk_state(env).joint_vel.square().sum(dim=-1)


def dof_acc(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = walk_state(env)
    return ((state.last_joint_vel - state.joint_vel) / state.dt).square().sum(dim=-1)


def root_acc(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = walk_state(env)
    return ((state.last_root_vel - state.root_vel) / state.dt).square().sum(dim=-1)


def _clip_actions(actions: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        (
            actions[:, :12].clamp(-LEG_ACTION_LIMIT, LEG_ACTION_LIMIT),
            actions[:, 12:].clamp(-FREQUENCY_LIMIT, FREQUENCY_LIMIT),
        ),
        dim=-1,
    )


def action_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
    manager = env.action_manager
    return (_clip_actions(manager.prev_action) - _clip_actions(manager.action)).square().sum(dim=-1)


def dof_pos_limits(env: ManagerBasedRlEnv) -> torch.Tensor:
    _, data, legs = _legs(env)
    limits = data.joint_pos_limits[:, legs]
    margin = 0.5 * (1.0 - SOFT_DOF_POS_LIMIT) * (limits[..., 1] - limits[..., 0])
    pos = data.joint_pos[:, legs]
    return ((pos < limits[..., 0] + margin) | (pos > limits[..., 1] - margin)).float().sum(dim=-1)


def actions_in_range(env: ManagerBasedRlEnv) -> torch.Tensor:
    raw = env.action_manager.action[:, :12]
    return (raw - raw.clamp(-LEG_ACTION_LIMIT, LEG_ACTION_LIMIT)).abs().sum(dim=-1)


def action_pos_limits(env: ManagerBasedRlEnv) -> torch.Tensor:
    _, data, legs = _legs(env)
    limits = data.joint_pos_limits[:, legs]
    target = data.default_joint_pos[:, legs] + env.action_manager.action[:, :12]
    return ((target < limits[..., 0]) | (target > limits[..., 1])).float().sum(dim=-1)


class torque_limits:
    """Torque above the motor's limit."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self.limits = _effort_limits(env, cfg.params["effort_limits"])

    def __call__(self, env: ManagerBasedRlEnv, effort_limits) -> torch.Tensor:
        return (_leg_torques(env).abs() - self.limits).clamp(min=0.0).sum(dim=-1)


class torque_tiredness:
    """Squared torque as a fraction of the motor's limit."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self.limits = _effort_limits(env, cfg.params["effort_limits"])

    def __call__(self, env: ManagerBasedRlEnv, effort_limits) -> torch.Tensor:
        return (_leg_torques(env) / self.limits).square().clamp(max=1.0).sum(dim=-1)


def _effort_limits(env: ManagerBasedRlEnv, effort_limits: dict[str, float]) -> torch.Tensor:
    import re

    state = walk_state(env)
    names = [state.robot.joint_names[i] for i in state.leg_ids.tolist()]
    values = [next(v for pattern, v in effort_limits.items() if re.fullmatch(pattern, name)) for name in names]
    return torch.tensor(values, device=env.device)


def power(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = walk_state(env)
    return (_leg_torques(env) * state.joint_vel).clamp(min=0.0).sum(dim=-1)


def feet_slip(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = walk_state(env)
    speed = ((state.last_feet_pos - state.feet_pos) / state.dt).square().sum(dim=-1)
    return (speed * state.feet_contact.float()).sum(dim=-1) * (env.episode_length_buf > 1).float()


def feet_roll(env: ManagerBasedRlEnv) -> torch.Tensor:
    return walk_state(env).feet_roll.square().sum(dim=-1)


def feet_yaw_diff(env: ManagerBasedRlEnv) -> torch.Tensor:
    yaw = walk_state(env).feet_yaw
    return wrap(yaw[:, 1] - yaw[:, 0]).square()


def feet_yaw_mean(env: ManagerBasedRlEnv) -> torch.Tensor:
    yaw = walk_state(env).feet_yaw
    mean = yaw.mean(dim=-1) + torch.pi * ((yaw[:, 1] - yaw[:, 0]).abs() > torch.pi).float()
    return wrap(base_yaw(env) - mean).square()


def feet_distance(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Feet closer than 0.192 m sideways while walking, wider than 0.154 m while standing."""
    state = walk_state(env)
    yaw = base_yaw(env)
    delta = state.feet_pos[:, 1] - state.feet_pos[:, 0]
    distance = (torch.cos(yaw) * delta[:, 1] - torch.sin(yaw) * delta[:, 0]).abs()
    ratio = (state.command().twist.norm(dim=-1) / 0.1).clamp(0.0, 1.0)
    too_close = (FEET_DISTANCE_REF - distance).clamp(0.0, 0.1)
    too_wide = (distance - FEET_DISTANCE_REF * 0.8).clamp(0.0, 0.1) * 3.0
    return ratio * too_close + (1.0 - ratio) * too_wide


def feet_swing(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 for each foot that is in the air while it is its turn to swing."""
    contact = walk_state(env).feet_contact
    left, right = gait_term(env).swinging()
    return (left & ~contact[:, 0]).float() + (right & ~contact[:, 1]).float()


def hip_roll(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Hip roll away from zero while standing (legs straight below the hips)."""
    state, data, legs = _legs(env)
    hip_rolls = data.joint_pos[:, legs[[1, 7]]].abs().sum(dim=-1)
    return hip_rolls * state.command().still.float()


def ground_pressure(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Downward foot speed at touchdown: rewards soft steps."""
    state = walk_state(env)
    touchdown = (~state.last_feet_contact & state.feet_contact).float()
    return -(touchdown * state.feet_vel_filtered[..., 2].clamp(max=0.0)).sum(dim=-1)


def gait_phase_factor(env: ManagerBasedRlEnv) -> torch.Tensor:
    raw = env.action_manager.action[:, 12]
    return (raw - raw.clamp(-FREQUENCY_LIMIT, FREQUENCY_LIMIT)).abs()


def feet_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    """At slow speeds, lift the swinging foot at least 3 cm above the other one."""
    state = walk_state(env)
    z = state.feet_pos[..., 2]
    speed_ratio = 1.0 - (state.command().twist.norm(dim=-1) / 0.5).clamp(max=1.0)
    left, right = gait_term(env).swinging()
    left_ok = torch.exp(-(z[:, 0] - z[:, 1] - FEET_HEIGHT_REF).clamp(max=0.0).square() / 0.0005)
    right_ok = torch.exp(-(z[:, 1] - z[:, 0] - FEET_HEIGHT_REF).clamp(max=0.0).square() / 0.0005)
    left_error = (~left).float() + left.float() * left_ok
    right_error = (~right).float() + right.float() * right_ok
    return (2.0 - left_error - right_error) * speed_ratio
