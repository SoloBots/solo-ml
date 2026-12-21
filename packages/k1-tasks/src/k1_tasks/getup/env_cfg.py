"""Getting up from the ground on the Booster K1, following B-Human's K1 stand-up.

The robot, the scene and most of the domain randomization come from Team
Whirlwind's booster_mjlab (Apache-2.0), the motors from rl-k1-walk. What the
policy sees, does and is rewarded for follows B-Human's IsaacGymRL K1 stand-up
(envs/t1_stand_up.py and K1_Stand_Up.yaml, Apache-2.0):

* Actions: all 22 joints in radians around B-Human's default pose (actions.py).
* Observations: gravity, gyro, how far along the motion is, joint angles and
  speeds, the last actions, with B-Human's noise. No history.
* A keyframe reference motion for lying on the front and on the back (keyframes.py)
  that the rewards follow; episodes start anywhere in it (state.py).
* Rewards: all of B-Human's terms with their weights (rewards.py).
"""

from __future__ import annotations

import mjlab  # noqa: F401  (load mjlab before booster_mjlab.robots)
from booster_mjlab.robots.booster_k1.k1_constants import K1_JOINT_ORDER
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.terminations import time_out
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.noise import GaussianNoiseCfg

from k1_tasks import motors
from k1_tasks.getup import observations, rewards
from k1_tasks.getup.actions import GetUpActionCfg, clipped_actions
from k1_tasks.getup.state import GetUpState, reset_to_keyframe

JOINTS = tuple(K1_JOINT_ORDER)

# B-Human's default_joint_angles: the action offset. Everything else is 0.
DEFAULT_POSE = {".*_Hip_Pitch": -0.2, ".*_Knee_Pitch": 0.4, ".*_Ankle_Pitch": -0.25}

# B-Human K1_Stand_Up.yaml control: stiffness and damping per joint group.
GAINS = {
    ".*_Hip_Pitch": (80.0, 4.0),
    ".*_Hip_Roll": (80.0, 4.0),
    ".*_Hip_Yaw": (80.0, 4.0),
    ".*_Knee_Pitch": (80.0, 4.0),
    ".*_Ankle_Pitch": (35.0, 1.0),
    ".*_Ankle_Roll": (35.0, 1.0),
    ".*_Shoulder_.*": (40.0, 1.0),
    ".*_Elbow_.*": (40.0, 1.0),
    "Head_.*": (10.0, 1.0),
}

# K1_locomotion_all_joints URDF efforts, which torque_tiredness measures against.
TORQUE_REWARD_LIMITS = {
    "Head_.*": 6.0,
    ".*_Shoulder_.*": 14.0,
    ".*_Elbow_.*": 14.0,
    ".*_Hip_Pitch": 30.0,
    ".*_Hip_Roll": 35.0,
    ".*_Hip_Yaw": 20.0,
    ".*_Knee_Pitch": 40.0,
    ".*_Ankle_.*": 20.0,
}

EPISODE_LENGTH_S = 10.0
LS_ITERATIONS = 50

# B-Human's reward scales (K1_Stand_Up.yaml rewards.scales).
REWARD_WEIGHTS = {
    "tracking_ref_pose": 5.0,
    "orientation": -5.0,
    "torques": -2.0e-4,
    "torque_tiredness": -1.0e-2,
    "power": -2.0e-3,
    "lin_vel_z": -2.0,
    "ang_vel_xy": -0.2,
    "dof_vel": -1.0e-3,
    "dof_acc": -1.0e-7,
    "root_acc": -1.0e-5,
    "action_rate": -3.0,
    "dof_pos_limits": -1.0,
    "actions_in_range": -1.0,
    "action_pos_limits": -1.0,
    "feet_slip": -0.1,
    "fall": -100.0,
    "body_parts_vel_z": -0.1,
    "leg_torso_deviation_penalty": -10.0,
    "jump": -10.0,
    "collision": -0.01,
    "feet_distance": -1.0,
}

# B-Human's penalize_contacts_on: head, arms, hands, hips, shanks, ankles.
PENALIZED_BODIES = r"^(Head_.*|(Left|Right)_Arm_.*|(left|right)_hand_link|.*_Hip_.*|.*_Shank|.*_Ankle_Cross)$"


def _noise(std: float) -> GaussianNoiseCfg:
    return GaussianNoiseCfg(mean=0.0, std=std)


def _observations(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    booster_critic = cfg.observations["critic"].terms
    joints = SceneEntityCfg("robot", joint_names=JOINTS, preserve_order=True)

    def terms(noisy: bool) -> dict[str, ObservationTermCfg]:
        def noise(std: float):
            return _noise(std) if noisy else None

        return {
            "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity, noise=noise(0.01)),
            "base_ang_vel": ObservationTermCfg(
                func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}, noise=noise(0.1)
            ),
            "progress": ObservationTermCfg(func=observations.progress),
            "joint_pos": ObservationTermCfg(
                func=mdp.joint_pos_rel, params={"biased": True, "asset_cfg": joints}, noise=noise(0.01)
            ),
            "joint_vel": ObservationTermCfg(
                func=mdp.joint_vel_rel, params={"asset_cfg": joints}, noise=noise(0.1), scale=0.1
            ),
            "actions": ObservationTermCfg(func=clipped_actions),
        }

    actor = ObservationGroupCfg(terms=terms(noisy=True), enable_corruption=not play, concatenate_terms=True)
    critic_terms = terms(noisy=False)
    critic_terms["base_lin_vel"] = booster_critic["base_lin_vel"]
    critic_terms["base_height"] = ObservationTermCfg(func=observations.base_height)
    critic_terms["reference"] = ObservationTermCfg(func=observations.reference)
    critic = ObservationGroupCfg(terms=critic_terms, enable_corruption=False, concatenate_terms=True)
    cfg.observations = {"actor": actor, "critic": critic}


def _rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    params = {"torque_tiredness": {"effort_limits": TORQUE_REWARD_LIMITS}}
    cfg.rewards = {
        name: RewardTermCfg(func=getattr(rewards, name), weight=weight, params=params.get(name, {}))
        for name, weight in REWARD_WEIGHTS.items()
    }


def _sensors(cfg: ManagerBasedRlEnvCfg) -> None:
    sensors = {s.name: s for s in cfg.scene.sensors}
    penalized = ContactSensorCfg(
        name="penalized_contact",
        primary=ContactMatch(mode="body", entity="robot", pattern=PENALIZED_BODIES),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    cfg.scene.sensors = (sensors["feet_ground_contact"], penalized)


def getup_env_cfg(sides: tuple[str, ...] = ("front", "back"), play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = booster_k1_flat_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.sim.mujoco.ls_iterations = LS_ITERATIONS
    # A robot on the ground touches it with many bodies at once.
    cfg.sim.nconmax = 120
    cfg.sim.njmax = 800

    robot = cfg.scene.entities["robot"]
    robot.init_state.joint_pos = dict(DEFAULT_POSE)
    robot.init_state.pos = (0.0, 0.0, 0.6)
    sim_motors, _ = motors.with_gains(GAINS)
    motors.use_k1_motors(cfg, sim_motors)
    _sensors(cfg)

    cfg.actions = {
        "joint_pos": GetUpActionCfg(entity_name="robot", actuator_names=JOINTS, scale={".*": 1.0}, preserve_order=True)
    }
    cfg.commands = {}
    cfg.curriculum = {}
    cfg.metrics = {}

    # B-Human's reset into a keyframe replaces booster_mjlab's standing reset. Their
    # random kicks (every 2.5 s, ~0.15 m/s) replace booster_mjlab's harder pushes.
    for name in ("reset_base", "reset_robot_joints", "push_robot"):
        cfg.events.pop(name, None)
    cfg.events["reset_to_keyframe"] = EventTermCfg(func=reset_to_keyframe, mode="reset")
    cfg.events["kick_robot"] = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(2.5, 2.5),
        params={
            "velocity_range": {
                "x": (-0.15, 0.15),
                "y": (-0.15, 0.15),
                "z": (-0.15, 0.15),
                "roll": (-0.02, 0.02),
                "pitch": (-0.02, 0.02),
                "yaw": (-0.02, 0.02),
            }
        },
    )

    cfg.terminations = {
        "time_out": TerminationTermCfg(func=time_out, time_out=True),
        "fallen": TerminationTermCfg(
            func=GetUpState,
            params={
                "asset_name": "robot",
                "sides": sides,
                "joint_names": JOINTS,
                "foot_contact_sensor": "feet_ground_contact",
                "collision_sensor": "penalized_contact",
                "foot_bodies": ("left_foot_link", "right_foot_link"),
                "sole_sites": ("left_foot_sole", "right_foot_sole"),
            },
        ),
    }
    _observations(cfg, play)
    _rewards(cfg)
    return cfg
