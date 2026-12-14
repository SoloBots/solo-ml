"""Plain velocity-command walking on the Booster K1.

Starts from booster_mjlab's flat-ground K1 velocity task (Team Whirlwind, Apache-2.0)
in its PPO form, so no AMP, no motion data and no style reward, and adds a few
things borrowed from B-Human's IsaacGymRL K1 walk (Apache-2.0). Every change from
booster_mjlab is listed in ``_solo_changes`` so it is easy to see and to undo.
"""

from __future__ import annotations

import mjlab  # noqa: F401  (load mjlab before booster_mjlab.robots, see __init__.py)
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import (
    booster_k1_flat_env_cfg,
    booster_k1_rough_env_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from k1_walk.commands import SlowAndFastVelocityCommandCfg
from k1_walk.gait import GaitClockCfg, feet_swing
from k1_walk.rewards import base_height_l2, feet_too_close

# Sideways gap between the foot sites in the home pose is 0.192 m (B-Human's
# feet_distance_ref is the same). Below this the stance counts as too narrow.
MIN_FEET_DISTANCE = 0.15

# Trunk height above the soles in the home pose (0.5125 m root, sole 2.4 mm up).
BASE_HEIGHT = 0.51

# Command ranges for playing / evaluating. The training ranges grow through
# booster_mjlab's command curriculum up to x in (-1.5, 1.75) m/s.
PLAY_LIN_VEL_X = (-1.0, 1.5)
PLAY_LIN_VEL_Y = (-0.8, 0.8)
PLAY_ANG_VEL_Z = (-1.5, 1.5)

# booster_mjlab caps the constraint solver's line search at 20 steps. MuJoCo Warp 4
# then prints "linesearch iterations limit reached" for messy contacts (falls, soft
# ground). mjlab's default is 50.
LS_ITERATIONS = 50


def _solo_changes(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
    cfg.sim.mujoco.ls_iterations = LS_ITERATIONS

    # B-Human: keep the feet apart (their `feet_distance`, weight -1).
    cfg.rewards["feet_distance"] = RewardTermCfg(
        func=feet_too_close,
        weight=-10.0,  # 5 cm too narrow costs as much as a 20 % velocity tracking miss
        params={
            "min_distance": MIN_FEET_DISTANCE,
            "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
        },
    )

    # B-Human: keep the trunk at standing height (their `base_height`, -40 with
    # tracking weights a third of ours). Without it the policy crouches and falls
    # when told to stand. 5 cm too low costs 0.25 per step.
    cfg.rewards["base_height"] = RewardTermCfg(
        func=base_height_l2,
        weight=-100.0,
        params={
            "target_height": BASE_HEIGHT,
            "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot_sole", "right_foot_sole")),
        },
    )

    # B-Human: a fixed cost for falling (their `terminate`, -100). booster_mjlab has
    # none, and the first run's standing robots fell all the time (illegal_contact
    # about 8 per step at the end). -200 * 0.02 s = -4, about a second of reward.
    cfg.rewards["termination"] = RewardTermCfg(func=mdp.is_terminated, weight=-200.0)

    # B-Human: 10 % slow commands (|v| <= 0.2), so slow walking gets practised.
    assert cfg.commands is not None
    twist_cfg = cfg.commands["twist"]
    assert isinstance(twist_cfg, mdp.UniformVelocityCommandCfg)
    cfg.commands["twist"] = SlowAndFastVelocityCommandCfg.from_cfg(twist_cfg, rel_slow_envs=0.1)

    # B-Human: a gait clock and a reward for lifting the foot whose turn it is, so
    # the feet alternate instead of moving together (see gait.py). The clock must be
    # the last observation term, symmetry.py relies on it.
    cfg.commands["gait"] = GaitClockCfg(twist_command_name="twist")
    for group in ("actor", "critic"):
        cfg.observations[group].terms["gait"] = ObservationTermCfg(
            func=mdp.generated_commands, params={"command_name": "gait"}
        )
    cfg.rewards["feet_swing"] = RewardTermCfg(
        func=feet_swing,
        weight=3.0,
        params={"command_name": "gait", "sensor_name": "feet_ground_contact"},
    )

    if play:
        assert cfg.commands is not None
        twist = cfg.commands["twist"]
        assert isinstance(twist, mdp.UniformVelocityCommandCfg)
        twist.ranges.lin_vel_x = PLAY_LIN_VEL_X
        twist.ranges.lin_vel_y = PLAY_LIN_VEL_Y
        twist.ranges.ang_vel_z = PLAY_ANG_VEL_Z
    return cfg


def k1_walk_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Flat ground, the default: what a soccer field looks like to the robot."""
    return _solo_changes(booster_k1_flat_env_cfg(play=play), play)


def k1_walk_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Up to 10 cm of bumps and slopes, for a sturdier walk (slower to train)."""
    return _solo_changes(booster_k1_rough_env_cfg(play=play), play)
