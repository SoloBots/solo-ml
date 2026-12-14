"""Velocity-command walking on the Booster K1, following B-Human's K1 walk.

The robot, its motors, the scene and the domain randomization come from Team
Whirlwind's booster_mjlab (Apache-2.0). What the policy sees, does and is
rewarded for follows B-Human's IsaacGymRL K1 walk (envs/t1.py and K1.yaml,
Apache-2.0), the RoboCup champions' setup:

* Actions: 12 leg joints in radians around B-Human's default pose, plus a step
  frequency (gait.py). Arms and head hold still.
* Observations: the last 10 steps of gravity, gyro, leg joint angles and actions,
  plus the command, the gait clock and the leg joint speeds, with B-Human's noise.
* Commands: B-Human's ranges, 10 % standing, 10 % slow (commands.py).
* Rewards: all of B-Human's terms with their weights (rewards.py).
* Episodes end 0.1 s after the trunk drops below 0.2 m, or after 30 s (state.py).

No AMP, no motion data, no style reward.
"""

from __future__ import annotations

import dataclasses
import re

import mjlab  # noqa: F401  (load mjlab before booster_mjlab.robots, see __init__.py)
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import (
    booster_k1_flat_env_cfg,
    booster_k1_rough_env_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.terminations import time_out
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.noise import GaussianNoiseCfg

from k1_walk import rewards
from k1_walk.commands import WalkCommandCfg
from k1_walk.gait import GaitActionCfg, HoldPoseActionCfg, LegActionCfg, clipped_actions, gait_clock
from k1_walk.state import WalkState, base_height

LEG_JOINTS = tuple(
    f"{side}_{joint}"
    for side in ("Left", "Right")
    for joint in ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")
)
HELD_JOINTS = ("Head_.*", ".*_Shoulder_.*", ".*_Elbow_.*")

# B-Human's default_joint_angles. The root is 0.534 m above the soles in this pose.
DEFAULT_LEG_POSE = {".*_Hip_Pitch": -0.2, ".*_Knee_Pitch": 0.4, ".*_Ankle_Pitch": -0.25}
SPAWN_HEIGHT = 0.54

# B-Human's torque limits for the K1 legs (Nm). The motors' own peaks, which
# booster_mjlab uses, are much higher (hip pitch 68, hip roll 76, hip yaw 38.3,
# knee 112, ankles 38.3); a policy trained with those may ask the real robot for
# torques B-Human's walk never uses.
# K1.yaml control.torque_clipping: what the simulated motors can apply at most.
TORQUE_CLIP = {
    ".*_Hip_Pitch": 40.0,
    ".*_Hip_Roll": 50.0,
    ".*_Hip_Yaw": 30.0,
    ".*_Knee_Pitch": 56.0,
    ".*_Ankle_.*": 36.0,
}
# K1_locomotion.urdf efforts: the limits the torque_limits and torque_tiredness
# rewards measure against (B-Human's soft_torque_limit is 1).
TORQUE_REWARD_LIMITS = {
    ".*_Hip_Pitch": 30.0,
    ".*_Hip_Roll": 35.0,
    ".*_Hip_Yaw": 20.0,
    ".*_Knee_Pitch": 40.0,
    ".*_Ankle_.*": 20.0,
}

HISTORY = 10
EPISODE_LENGTH_S = 30.0

# Command ranges for play.py. Training uses B-Human's ranges (commands.py).
PLAY_LIN_VEL_X = (-1.0, 2.0)
PLAY_LIN_VEL_Y = (-1.0, 1.0)
PLAY_ANG_VEL_Z = (-1.5, 1.5)

# booster_mjlab caps the constraint solver's line search at 20 steps. MuJoCo Warp 4
# then prints "linesearch iterations limit reached" for messy contacts. mjlab's
# default is 50.
LS_ITERATIONS = 50

# B-Human's reward scales (K1.yaml rewards.scales). mjlab multiplies them by dt like B-Human.
REWARD_WEIGHTS = {
    "terminate": -100.0,
    "tracking_lin_vel_x": 0.75,
    "tracking_lin_vel_y": 0.75,
    "tracking_ang_vel": 0.375,
    "base_height": -40.0,
    "orientation": -5.0,
    "torques": -2.0e-4,
    "torque_tiredness": -1.0e-2,
    "power": -2.0e-3,
    "lin_vel_z": -2.0,
    "ang_vel_xy": -0.2,
    "dof_vel": -1.0e-4,
    "dof_acc": -1.0e-7,
    "root_acc": -1.0e-4,
    "action_rate": -1.0,
    "dof_pos_limits": -1.0,
    "actions_in_range": -1.0,
    "action_pos_limits": -1.0,
    "torque_limits": -0.01,
    "collision": -2.0,
    "feet_slip": -0.1,
    "feet_yaw_diff": -1.0,
    "feet_yaw_mean": -1.0,
    "feet_roll": -0.1,
    "feet_distance": -1.0,
    "feet_swing": 3.0,
    "ground_pressure": -0.1,
    "gait_phase_factor": -0.1,
    "hip_roll": -1.0,
    "feet_height": -0.25,
}


def _noise(std: float) -> GaussianNoiseCfg:
    return GaussianNoiseCfg(mean=0.0, std=std)


def _observations(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    booster_critic = cfg.observations["critic"].terms
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)

    def terms(noisy: bool) -> dict[str, ObservationTermCfg]:
        def noise(std: float):
            return _noise(std) if noisy else None

        return {
            # The last 10 steps (B-Human's history_size).
            "projected_gravity": ObservationTermCfg(
                func=mdp.projected_gravity, noise=noise(0.01), history_length=HISTORY
            ),
            "base_ang_vel": ObservationTermCfg(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_ang_vel"},
                noise=noise(0.1),
                history_length=HISTORY,
            ),
            "joint_pos": ObservationTermCfg(
                func=mdp.joint_pos_rel,
                params={"biased": True, "asset_cfg": legs},
                noise=noise(0.01),
                history_length=HISTORY,
            ),
            "actions": ObservationTermCfg(func=clipped_actions, history_length=HISTORY),
            # Only the current step.
            "command": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "twist"}),
            "gait": ObservationTermCfg(func=gait_clock),
            "joint_vel": ObservationTermCfg(
                func=mdp.joint_vel_rel, params={"asset_cfg": legs}, noise=noise(0.5), scale=0.1
            ),
        }

    actor = ObservationGroupCfg(terms=terms(noisy=True), enable_corruption=not play, concatenate_terms=True)
    critic_terms = terms(noisy=False)
    critic_terms["base_lin_vel"] = booster_critic["base_lin_vel"]
    critic_terms["base_height"] = ObservationTermCfg(func=base_height)
    critic_terms["foot_height"] = booster_critic["foot_height"]
    critic_terms["foot_contact"] = booster_critic["foot_contact"]
    critic = ObservationGroupCfg(terms=critic_terms, enable_corruption=False, concatenate_terms=True)
    cfg.observations = {"actor": actor, "critic": critic}


def _rewards(cfg: ManagerBasedRlEnvCfg, effort_limits: dict[str, float]) -> None:
    funcs = {
        "terminate": rewards.terminate,
        "tracking_lin_vel_x": rewards.tracking,
        "tracking_lin_vel_y": rewards.tracking,
        "tracking_ang_vel": rewards.tracking,
        "torque_tiredness": rewards.torque_tiredness,
        "torque_limits": rewards.torque_limits,
    }
    params = {
        "tracking_lin_vel_x": {"axis": 0},
        "tracking_lin_vel_y": {"axis": 1},
        "tracking_ang_vel": {"axis": 2},
        "torque_tiredness": {"effort_limits": effort_limits},
        "torque_limits": {"effort_limits": effort_limits},
    }
    cfg.rewards = {
        name: RewardTermCfg(
            func=funcs[name] if name in funcs else getattr(rewards, name), weight=weight, params=params.get(name, {})
        )
        for name, weight in REWARD_WEIGHTS.items()
    }


def _clip_leg_torques(cfg: ManagerBasedRlEnvCfg) -> None:
    """Caps the leg actuators at B-Human's TORQUE_CLIP (MuJoCo actuator force range)."""
    robot = cfg.scene.entities["robot"]
    assert robot.articulation is not None
    actuators = []
    clipped: set[str] = set()
    for actuator in robot.articulation.actuators:
        patterns = [p for p in actuator.target_names_expr if p in TORQUE_CLIP]
        if patterns:
            if len({TORQUE_CLIP[p] for p in patterns}) != 1 or len(patterns) != len(actuator.target_names_expr):
                raise ValueError(f"actuator group {actuator.target_names_expr} mixes torque limits")
            actuator = dataclasses.replace(actuator, effort_limit=TORQUE_CLIP[patterns[0]])
            clipped.update(patterns)
        actuators.append(actuator)
    if clipped != set(TORQUE_CLIP):
        raise ValueError(f"no actuator group for {sorted(set(TORQUE_CLIP) - clipped)} in booster_mjlab's K1")
    # A new articulation: booster_mjlab's is a module-level constant.
    robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(actuators))
    for joint in LEG_JOINTS:
        if sum(bool(re.fullmatch(p, joint)) for p in TORQUE_CLIP) != 1:
            raise ValueError(f"{joint} needs exactly one TORQUE_CLIP entry")


def _bhuman(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
    cfg.sim.mujoco.ls_iterations = LS_ITERATIONS
    cfg.episode_length_s = EPISODE_LENGTH_S

    # B-Human's default leg pose; arms stay as booster_mjlab has them.
    robot = cfg.scene.entities["robot"]
    joint_pos = {
        k: v for k, v in robot.init_state.joint_pos.items() if "Hip" not in k and "Knee" not in k and "Ankle" not in k
    }
    robot.init_state.joint_pos = {**joint_pos, **DEFAULT_LEG_POSE}
    robot.init_state.pos = (0.0, 0.0, SPAWN_HEIGHT)

    # B-Human's spawn: anywhere within 1 m, any heading, up to ~0.3 m/s and ~1 rad/s.
    reset_base = cfg.events["reset_base"]
    reset_base.params["pose_range"].update({"x": (-1.0, 1.0), "y": (-1.0, 1.0)})
    reset_base.params["velocity_range"].update(
        {
            "x": (-0.3, 0.3),
            "y": (-0.3, 0.3),
            "z": (0.0, 0.1),
            "roll": (-1.0, 1.0),
            "pitch": (-1.0, 1.0),
            "yaw": (-1.0, 1.0),
        }
    )

    cfg.actions = {
        "joint_pos": LegActionCfg(
            entity_name="robot", actuator_names=LEG_JOINTS, scale={".*": 1.0}, preserve_order=True
        ),
        "gait": GaitActionCfg(command_name="twist"),
        "hold_pose": HoldPoseActionCfg(actuator_names=HELD_JOINTS),
    }

    twist = WalkCommandCfg()
    if play:
        twist.lin_vel_x, twist.lin_vel_y, twist.ang_vel_z = PLAY_LIN_VEL_X, PLAY_LIN_VEL_Y, PLAY_ANG_VEL_Z
    cfg.commands = {"twist": twist}

    cfg.terminations = {
        "time_out": TerminationTermCfg(func=time_out, time_out=True),
        "fallen": TerminationTermCfg(
            func=WalkState,
            params={
                "asset_name": "robot",
                "command_name": "twist",
                "foot_contact_sensor": "feet_ground_contact",
                "collision_sensor": "non_foot_ground_contact",
                "leg_joints": LEG_JOINTS,
                "foot_bodies": ("left_foot_link", "right_foot_link"),
                "sole_sites": ("left_foot_sole", "right_foot_sole"),
            },
        ),
    }
    _observations(cfg, play)
    _clip_leg_torques(cfg)
    _rewards(cfg, TORQUE_REWARD_LIMITS)

    # booster_mjlab's curricula need its own command class. B-Human has none.
    cfg.curriculum = {}
    terrain = cfg.scene.terrain
    if terrain is not None and terrain.terrain_generator is not None:
        terrain.terrain_generator.curriculum = False
    return cfg


def k1_walk_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Flat ground, the default: what a soccer field looks like to the robot."""
    return _bhuman(booster_k1_flat_env_cfg(play=play), play)


def k1_walk_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Up to 10 cm of bumps and slopes, for a sturdier walk (slower to train)."""
    return _bhuman(booster_k1_rough_env_cfg(play=play), play)
