"""Walking to a ball and kicking it on the Booster K1, following B-Human's K1 kick.

Built on rl-k1-walk: the same robot, motors, scene, domain randomization, leg and
step-frequency actions and most walking rewards. What changes follows B-Human's
IsaacGymRL K1 ball task (envs/t1_ball.py and K1_Ball.yaml, Apache-2.0):

* A ball (ball.py) and a kick request instead of a velocity command (state.py).
* Observations: no history; the ball, the request and the kick flags instead of
  the command (observations.py).
* Rewards: B-Human's kick weights for the walking terms plus their ball terms
  (rewards.py), at the values of their first training stage (params.py).
* Episodes end 0.1 s after the trunk drops below 0.3 m, after the fourth kick, or
  after 30 s.
* Training goes through stage 0 (walking from velocity commands, given where the
  ball would be) and B-Human's stages 1-7 in one run (stages.py). For stage 0 the
  environment also has the walk's command and tracking rewards, unused (weight 0)
  in the kick stages.
"""

from __future__ import annotations

import mjlab  # noqa: F401  (load mjlab before booster_mjlab.robots)
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg
from k1_walk import env_cfg as walk_cfg
from k1_walk import rewards as walk_rewards
from k1_walk.commands import WalkCommandCfg
from k1_walk.gait import HoldPoseActionCfg, LegActionCfg, clipped_actions, gait_clock
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.terminations import time_out
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.noise import GaussianNoiseCfg

from k1_tasks.kick import observations, rewards
from k1_tasks.kick.actions import KickGaitActionCfg
from k1_tasks.kick.ball import ball_cfg
from k1_tasks.kick.params import STAGE_1_REWARDS, TRACKING_REWARDS
from k1_tasks.kick.rl_cfg import kick_ppo_runner_cfg
from k1_tasks.kick.stages import DEFAULT_STAGE_ITERATIONS, KickStage, stage_starts
from k1_tasks.kick.state import KickState, kicks_done, reset_ball, respawn_ball

EPISODE_LENGTH_S = 30.0

# B-Human's K1_Ball.yaml rewards.scales: walking terms, then the ball (params.py).
REWARD_WEIGHTS = {
    "terminate": -100.0,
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
    "collision": -1.0,
    "feet_slip": -0.1,
    "feet_yaw_diff": -0.25,
    "feet_yaw_mean": -0.25,
    "feet_roll": -0.1,
    "feet_distance": -0.25,
    "ground_pressure": -0.1,
    "gait_phase_factor": -0.1,
    "feet_height": -0.25,
    "ball_sole_yaw": 0.0,
    **STAGE_1_REWARDS,
    # Stage 0 only (stages.py).
    **{name: 0.0 for name in TRACKING_REWARDS},
}
# Terms that are the same as the walk's.
FROM_WALK = (
    "terminate", "torques", "torque_tiredness", "power", "lin_vel_z", "ang_vel_xy", "dof_vel", "dof_acc",
    "root_acc", "action_rate", "dof_pos_limits", "actions_in_range", "action_pos_limits", "torque_limits",
    "collision", "feet_slip", "feet_yaw_diff", "feet_yaw_mean", "feet_roll", "ground_pressure", "gait_phase_factor",
)  # fmt: skip


def _noise(std: float) -> GaussianNoiseCfg:
    return GaussianNoiseCfg(mean=0.0, std=std)


def _observations(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    booster_critic = cfg.observations["critic"].terms
    legs = SceneEntityCfg("robot", joint_names=walk_cfg.LEG_JOINTS, preserve_order=True)

    def terms(noisy: bool) -> dict[str, ObservationTermCfg]:
        def noise(std: float):
            return _noise(std) if noisy else None

        return {
            "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity, noise=noise(0.01)),
            "base_ang_vel": ObservationTermCfg(
                func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}, noise=noise(0.1)
            ),
            "gait": ObservationTermCfg(func=gait_clock),
            "joint_pos": ObservationTermCfg(
                func=mdp.joint_pos_rel, params={"biased": True, "asset_cfg": legs}, noise=noise(0.01)
            ),
            "joint_vel": ObservationTermCfg(
                func=mdp.joint_vel_rel, params={"asset_cfg": legs}, noise=noise(0.5), scale=0.1
            ),
            "actions": ObservationTermCfg(func=clipped_actions),
            "ball": ObservationTermCfg(func=observations.ball, params={"noisy": noisy}),
        }

    actor = ObservationGroupCfg(terms=terms(noisy=not play), enable_corruption=not play, concatenate_terms=True)
    critic_terms = terms(noisy=False)
    critic_terms["base_lin_vel"] = booster_critic["base_lin_vel"]
    critic_terms["base_height"] = ObservationTermCfg(func=observations.base_height)
    critic_terms["kick_pose"] = ObservationTermCfg(func=observations.kick_pose)
    critic = ObservationGroupCfg(terms=critic_terms, enable_corruption=False, concatenate_terms=True)
    cfg.observations = {"actor": actor, "critic": critic}


def _rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    limits = {"effort_limits": walk_cfg.TORQUE_REWARD_LIMITS}
    params = {
        "torque_tiredness": limits,
        "torque_limits": limits,
        "tracking_lin_vel_x": {"axis": 0},
        "tracking_lin_vel_y": {"axis": 1},
        "tracking_ang_vel": {"axis": 2},
    }
    cfg.rewards = {
        name: RewardTermCfg(
            func=walk_rewards.tracking
            if name in TRACKING_REWARDS
            else getattr(walk_rewards if name in FROM_WALK else rewards, name),
            weight=weight,
            params=params.get(name, {}),
        )
        for name, weight in REWARD_WEIGHTS.items()
    }


def kick_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = booster_k1_flat_env_cfg(play=play)
    cfg.sim.mujoco.ls_iterations = walk_cfg.LS_ITERATIONS
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.scene.entities["ball"] = ball_cfg()

    # The walk's robot: B-Human's default leg pose, booster_mjlab's arms.
    robot = cfg.scene.entities["robot"]
    joint_pos = {
        k: v for k, v in robot.init_state.joint_pos.items() if "Hip" not in k and "Knee" not in k and "Ankle" not in k
    }
    robot.init_state.joint_pos = {**joint_pos, **walk_cfg.DEFAULT_LEG_POSE}
    robot.init_state.pos = (0.0, 0.0, walk_cfg.SPAWN_HEIGHT)
    walk_cfg._k1_motors(cfg)

    # B-Human's kick spawn: anywhere within 1 m, any heading, nearly still.
    reset_base = cfg.events["reset_base"]
    reset_base.params["pose_range"].update({"x": (-1.0, 1.0), "y": (-1.0, 1.0)})
    reset_base.params["velocity_range"].update(
        {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.05), "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.1, 0.1)}
    )
    # After the robot's reset events (dict order), so the ball is placed around the robot.
    cfg.events["reset_ball"] = EventTermCfg(func=reset_ball, mode="reset")
    cfg.events["respawn_ball"] = EventTermCfg(func=respawn_ball, mode="step")

    cfg.actions = {
        "joint_pos": LegActionCfg(
            entity_name="robot", actuator_names=walk_cfg.LEG_JOINTS, scale={".*": 1.0}, preserve_order=True
        ),
        "gait": KickGaitActionCfg(),
        "hold_pose": HoldPoseActionCfg(actuator_names=walk_cfg.HELD_JOINTS),
    }
    # Stage 0's velocity commands (B-Human's walk ranges). The kick's gait never stops,
    # so no standing commands.
    cfg.commands = {"twist": WalkCommandCfg(still_proportion=0.0)}
    cfg.curriculum = {}
    if not play:
        steps = kick_ppo_runner_cfg().num_steps_per_env
        cfg.curriculum["kick_stage"] = CurriculumTermCfg(
            func=KickStage,
            params={"starts": stage_starts(DEFAULT_STAGE_ITERATIONS, steps), "base_weights": dict(REWARD_WEIGHTS)},
        )
    cfg.metrics = {}
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=time_out, time_out=True),
        "fallen": TerminationTermCfg(
            func=KickState,
            params={
                "asset_name": "robot",
                "ball_name": "ball",
                "command_name": "twist",
                "foot_contact_sensor": "feet_ground_contact",
                "collision_sensor": "non_foot_ground_contact",
                "leg_joints": walk_cfg.LEG_JOINTS,
                "foot_bodies": ("left_foot_link", "right_foot_link"),
                "sole_sites": ("left_foot_sole", "right_foot_sole"),
            },
        ),
        "kicks_done": TerminationTermCfg(func=kicks_done, time_out=True),
    }
    _observations(cfg, play)
    _rewards(cfg)
    return cfg
