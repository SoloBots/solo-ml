"""B-Human's K1 get-up rewards (IsaacGymRL envs/t1_stand_up.py, Apache-2.0), ported to mjlab.

Each function is the ``_reward_<name>`` of the same name in t1_stand_up.py, over all
22 joints. The weights (env_cfg.py) are B-Human's ``rewards.scales``; mjlab
multiplies them by the step time like B-Human does.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from k1_tasks.getup.state import getup_state

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# B-Human K1_Stand_Up.yaml rewards.
TRACKING_JOINT_SIGMA = 0.5
TRACKING_TORSO_SIGMA = 0.15
TRACKING_JOINT_MAX_TORSO_DIFF_SIGMA = 0.25
PENALTY_JOINT_FIRST_KEYFRAME_THRESHOLD = 0.1
PENALTY_JOINT_THRESHOLD = 0.5
PENALTY_TORSO_THRESHOLD = 0.25
TRACKING_PENALTY_TORSO_WEIGHT = 0.5
FEET_DISTANCE_REF = 0.2
COLLISION_FORCE = 100.0
SETTLE_STEPS = 20  # some penalties start after the robot has dropped onto the ground

# Joint groups in the 22-joint order (keyframes.py).
HEAD = slice(0, 2)
ARMS = slice(2, 10)
HEAD_AND_ARMS = slice(0, 10)
LEGS = slice(10, 22)
# Columns of ankle_yaw_hip_roll_weights: hip roll, hip yaw, ankle pitch, ankle roll.
WEIGHTED_LEG_JOINTS = ((11, 17), (12, 18), (14, 20), (15, 21))


def _view(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Current joints, torso roll/pitch and trunk height, comparable to state.target."""
    state = getup_state(env)
    joints = state.robot.data.joint_pos[:, state.joint_ids]
    return torch.cat((joints, state.torso_rot, state.base_height.unsqueeze(-1)), dim=-1)


def _idx(env: ManagerBasedRlEnv):
    state = getup_state(env)
    return state, (state.side, state.keyframe)


def tracking_ref_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Follow the reference joints, torso tilt and height. Nothing after a fall."""
    state, idx = _idx(env)
    m = state.motion
    diff = _view(env) - state.target
    joints = torch.exp(-diff[:, :-3].square() / TRACKING_JOINT_SIGMA)
    joints[:, ARMS] *= m.arm_weight[idx].unsqueeze(-1)
    joints[:, LEGS] *= m.leg_weight[idx].unsqueeze(-1)
    weights = m.ankle_yaw_hip_roll_weights[idx]
    for column, (left, right) in enumerate(WEIGHTED_LEG_JOINTS):
        joints[:, left] *= weights[:, column]
        joints[:, right] *= weights[:, column]
    torso_error = diff[:, -3:-1].square()
    # Joint tracking only counts as much as the torso is where it should be.
    torso_scaling = torch.exp(-torso_error / TRACKING_JOINT_MAX_TORSO_DIFF_SIGMA).sum(dim=-1) / 2.0
    joint_reward = joints.sum(dim=-1) * torso_scaling
    torso_reward = torch.exp(-torso_error / TRACKING_TORSO_SIGMA).sum(dim=-1) * m.torso_weight[idx]
    height_factor = torch.exp(-(-diff[:, -1]).clamp(min=0.0).square() / 0.01)
    return (joint_reward + torso_reward) * (1.25 * height_factor) * (~state.fall).float()


def leg_torso_deviation_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Joints, torso or height too far from the reference; hard in the first keyframe."""
    state, idx = _idx(env)
    diff = _view(env) - state.target
    first = state.keyframe == 0
    ratio = (state.timer / state.motion.time[idx]).clamp(0.0, 1.0)
    threshold = torch.full_like(diff[:, :-3], PENALTY_JOINT_THRESHOLD)
    first_threshold = PENALTY_JOINT_FIRST_KEYFRAME_THRESHOLD * (1.0 - ratio) + ratio * PENALTY_JOINT_THRESHOLD
    threshold = torch.where(first.unsqueeze(-1), first_threshold.unsqueeze(-1), threshold)
    threshold[:, HEAD] = PENALTY_JOINT_FIRST_KEYFRAME_THRESHOLD
    joints = (diff[:, :-3].abs() - threshold).clamp(min=0.0).sum(dim=-1) * (1.0 - TRACKING_PENALTY_TORSO_WEIGHT)
    joints = torch.where(first, joints * (10.0 * (1.0 - ratio) + ratio), joints)
    torso = (diff[:, -3:-1].abs() - PENALTY_TORSO_THRESHOLD).clamp(min=0.0).sum(dim=-1) * TRACKING_PENALTY_TORSO_WEIGHT
    height = (-diff[:, -1]).clamp(min=0.0) / 0.1
    return joints + torso + height


def orientation(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Upright trunk, once the motion is over."""
    state = getup_state(env)
    tilt = state.robot.data.projected_gravity_b[:, :2].square().sum(dim=-1)
    return tilt * (state.progress >= 1.0).float() * (env.episode_length_buf >= SETTLE_STEPS).float()


def collision(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Ground contact force above 100 N on the head, arms, hips, shanks and ankles."""
    state = getup_state(env)
    force = env.scene[state.collision_sensor].data.force
    over = (force.norm(dim=-1) - COLLISION_FORCE).clamp(min=0.0).sum(dim=-1)
    return over * (env.episode_length_buf >= SETTLE_STEPS).float()


def lin_vel_z(env: ManagerBasedRlEnv) -> torch.Tensor:
    return getup_state(env).filtered_lin_vel[:, 2].square()


def ang_vel_xy(env: ManagerBasedRlEnv) -> torch.Tensor:
    return getup_state(env).robot.data.root_link_ang_vel_b[:, :2].square().sum(dim=-1)


def _torques(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = getup_state(env)
    return state.robot.data.qfrc_actuator[:, state.joint_ids]


def torques(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _torques(env).square().sum(dim=-1)


def dof_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Joint speeds; head x2 and arms x(per keyframe) count more."""
    state, idx = _idx(env)
    ratio = torch.ones_like(state.joint_vel)
    ratio[:, HEAD] = 2.0
    ratio[:, ARMS] = state.motion.arm_vel_penalty[idx].unsqueeze(-1)
    return (state.joint_vel * ratio).square().sum(dim=-1)


def dof_acc(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = getup_state(env)
    return ((state.last_joint_vel - state.joint_vel) / state.dt).square().sum(dim=-1)


def root_acc(env: ManagerBasedRlEnv) -> torch.Tensor:
    state, idx = _idx(env)
    acc = ((state.last_root_vel - state.root_vel) / state.dt).square().sum(dim=-1)
    return torch.where(state.motion.extra_balance_penalty[idx], acc * 10.0, acc)


def action_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Action changes; head and arms x1.5, everything x2 in the first keyframe."""
    from k1_tasks.getup.actions import clip_actions

    state = getup_state(env)
    manager = env.action_manager
    diff = clip_actions(manager.prev_action) - clip_actions(manager.action)
    diff[:, HEAD_AND_ARMS] *= 1.5
    rate = diff.square().sum(dim=-1)
    return torch.where(state.keyframe == 0, rate * 2.0, rate)


def dof_pos_limits(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = getup_state(env)
    data = state.robot.data
    limits = data.joint_pos_limits[:, state.joint_ids]
    pos = data.joint_pos[:, state.joint_ids]
    return ((pos < limits[..., 0]) | (pos > limits[..., 1])).float().sum(dim=-1)


def actions_in_range(env: ManagerBasedRlEnv) -> torch.Tensor:
    from k1_tasks.getup.actions import clip_actions

    raw = env.action_manager.action
    return (raw - clip_actions(raw)).abs().sum(dim=-1)


def action_pos_limits(env: ManagerBasedRlEnv) -> torch.Tensor:
    from k1_tasks.getup.actions import clip_actions

    state = getup_state(env)
    data = state.robot.data
    limits = data.joint_pos_limits[:, state.joint_ids]
    target = data.default_joint_pos[:, state.joint_ids] + clip_actions(env.action_manager.action)
    return ((target < limits[..., 0]) | (target > limits[..., 1])).float().sum(dim=-1)


def _effort_limits(env: ManagerBasedRlEnv, effort_limits: dict[str, float]) -> torch.Tensor:
    state = getup_state(env)
    names = [state.robot.joint_names[i] for i in state.joint_ids.tolist()]
    values = [next(v for pattern, v in effort_limits.items() if re.fullmatch(pattern, name)) for name in names]
    return torch.tensor(values, device=env.device)


class torque_tiredness:
    """Squared torque as a fraction of the joint's limit; arms count double."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self.limits = _effort_limits(env, cfg.params["effort_limits"])
        self.ratio = torch.ones_like(self.limits)
        self.ratio[ARMS] = 2.0

    def __call__(self, env: ManagerBasedRlEnv, effort_limits) -> torch.Tensor:
        return (_torques(env) * self.ratio / self.limits).square().clamp(max=self.ratio).sum(dim=-1)


def power(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = getup_state(env)
    return (_torques(env) * state.joint_vel).clamp(min=0.0).sum(dim=-1)


def feet_slip(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Feet sliding on the ground, in the keyframes where the feet should be planted."""
    state, idx = _idx(env)
    speed = ((state.last_feet_pos - state.feet_pos) / state.dt).square().sum(dim=-1)
    slip = (speed * state.feet_contact.float()).sum(dim=-1) * (env.episode_length_buf > 1).float()
    return slip * state.motion.feet_slip_jump_penalty[idx].float()


def body_parts_vel_z(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = getup_state(env)
    return ((state.last_feet_pos - state.feet_pos) / state.dt)[..., 2].square().sum(dim=-1)


def fall(env: ManagerBasedRlEnv) -> torch.Tensor:
    return getup_state(env).fall.float()


def jump(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Both feet in the air, in the keyframes where the feet should be planted."""
    state, idx = _idx(env)
    airborne = ~state.feet_contact[:, 0] & ~state.feet_contact[:, 1]
    return (airborne & state.motion.feet_slip_jump_penalty[idx]).float()


def feet_distance(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Feet closer than 0.2 m sideways."""
    from mjlab.utils.lab_api.math import euler_xyz_from_quat

    state = getup_state(env)
    yaw = euler_xyz_from_quat(state.robot.data.root_link_quat_w)[2]
    delta = state.feet_pos[:, 1] - state.feet_pos[:, 0]
    distance = (torch.cos(yaw) * delta[:, 1] - torch.sin(yaw) * delta[:, 0]).abs()
    return (FEET_DISTANCE_REF - distance).clamp(0.0, 0.1)
