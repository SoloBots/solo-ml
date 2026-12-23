"""B-Human's kick parameters (K1_Ball.yaml), at the values for the first training stage.

B-Human trains the kick in about six stages, changing these values between them
(see the "Training kick" section of their README, summarized in the task README).
Here they are stages 1-7, after a stage 0 that only walks (B-Human starts the kick
from such a walk, ``K1_walk_start_for_kick.pth``). By default one run goes through
all of them on an iteration schedule (stages.py); ``--stage N`` in train.py trains
one stage instead.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass
class KickParams:
    # Kick requests (ball.kick_strong / kick_normal).
    strong_range: float = 20.0
    normal_range: tuple[float, float] = (0.5, 20.0)
    # Ball placement (randomization.init_ball_*, commands.*).
    init_ball_pos_x: tuple[float, float] = (0.4, 1.5)
    init_ball_pos_far_x: tuple[float, float] = (0.6, 1.5)
    init_ball_vel: tuple[float, float] = (0.0, 7.5)
    force_ball_close: float = 0.1
    keep_old_ball_when_reset: float = 0.2
    ball_freeze_at_kick: float = 0.2
    # rewards.episode_number_of_kicks and rewards.ball_parameters.
    episode_number_of_kicks: int = 3
    time_after_kick: int = 20
    kick_pose_y_off: float = 0.06
    ball_kicked_start_counter: int = 1
    ball_kicked_max_counter: int = 50
    ball_kicked_clipped_counter: int = 10
    ball_walk_vision_sigma: float = 0.75
    ball_walk_direction_sigma: float = 0.75
    kick_direction_sigma_range: float = 1.0
    kick_direction_sigma_just_hit: float = 1.0
    ball_velocity_range_sigma_scale: float = 1.0
    ball_avoidance_range: float = 0.55
    kick_pose_x: tuple[float, float] = (0.0, -0.35)
    ball_distance_offset: float = 0.3
    ball_rotation_offset: float = 0.1
    base_height_scaling: tuple[float, float] = (0.45, 0.49)
    kick_pose_increase_value: float = 0.025
    clip_max_speed_near_ball: float = 0.5
    kick_direction_negative_factor: float = 0.1
    negative_walk_speed_factor: float = 1.0
    target_sole_yaw_angle: float = 0.0
    target_sole_yaw_sigma: float = 1.0
    disable_sole_yaw_direction_penalty: bool = False
    disable_deviation_flag: bool = True
    disable_extra_deviation_flag: bool = True
    # The training stage these values belong to (apply_stage), for the ONNX metadata.
    stage: int = 1
    # Stage 0: walk from velocity commands, given in the ball's observation slots.
    walk_only: bool = False
    # PPO's KL target (B-Human: 0.003 from their stage 5, our 6); None keeps rl_cfg's.
    desired_kl: float | None = None
    # Ball position noise for the policy (noise.ball_pos_noise_*): standard deviation
    # from the first value near the robot to the second at 10 m.
    ball_pos_noise_x: tuple[float, float] = (0.03, 2.0)
    ball_pos_noise_y: tuple[float, float] = (0.03, 0.35)


KICK = KickParams()

# Reward weights per stage: B-Human's rewards.scales and the README's changes.
STAGE_1_REWARDS = {
    "ball_kick_velocity": 4.0,
    "ball_kick_velocity_strong": 5.0,
    "ball_kick_direction": 10.0,
    "ball_walk_speed": 2.0,
    "ball_walk_target_overshoot": -100.0,
    "feet_swing": 3.0,
}

# B-Human's README, "Training kick": what changes in each stage (cumulative). Their
# list numbers two stages "3"; here they are 3 and 4, so their 4-6 are 5-7. Of their
# PPO changes, the KL target is here (desired_kl); the learning-rate floor of 1e-5 is
# RSL-RL's default, and their entropy bounds are not ported. Their last stage also
# raises probabilities of features not ported here (random ball resets and pushes,
# heavy balls); those are left out.
STAGES: dict[int, tuple[dict, dict]] = {
    0: ({"walk_only": True}, {}),  # walking only, see stage_reward_weights
    1: ({}, {}),
    2: (
        {
            "target_sole_yaw_angle": 1.5705,
            "disable_sole_yaw_direction_penalty": True,
            "disable_deviation_flag": False,
        },
        {"ball_sole_yaw": 25.0},
    ),
    3: (
        {"target_sole_yaw_sigma": 0.1},
        {"ball_walk_speed": 1.0, "ball_sole_yaw": 15.0},
    ),
    4: (
        {"disable_sole_yaw_direction_penalty": False, "kick_direction_negative_factor": 3.0},
        {"ball_sole_yaw": 5.0, "ball_walk_target_overshoot": -10.0, "feet_swing": 0.75},
    ),
    5: ({"kick_direction_sigma_range": 0.75, "kick_direction_sigma_just_hit": 0.5}, {}),
    6: (
        {"kick_direction_sigma_range": 0.25, "desired_kl": 0.003},
        {"ball_sole_yaw": 0.0, "ball_walk_speed": 1.0},
    ),
    7: (
        {"kick_pose_increase_value": 0.2, "ball_distance_offset": 0.7, "ball_rotation_offset": 0.2},
        {"ball_kick_direction": 5.0, "ball_walk_speed": 0.75},
    ),
}


# Stage 0's walking rewards: the walk's velocity tracking (k1_walk REWARD_WEIGHTS).
# Their weight is 0 in the kick stages, and the ball terms' is 0 in stage 0.
TRACKING_REWARDS = {"tracking_lin_vel_x": 0.75, "tracking_lin_vel_y": 0.75, "tracking_ang_vel": 0.375}
BALL_REWARDS = (*(name for name in STAGE_1_REWARDS if name != "feet_swing"), "ball_sole_yaw")


def apply_stage(stage: int) -> dict[str, float]:
    """Sets KICK to ``stage``'s values and returns the reward weights that change from stage 1's."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {sorted(STAGES)}")
    params: dict = {}
    weights: dict = {}
    if stage == 0:
        params = dict(STAGES[0][0])
        weights = {**{name: 0.0 for name in BALL_REWARDS}, **TRACKING_REWARDS}
    for s in range(1, stage + 1):
        p, w = STAGES[s]
        params.update(p)
        weights.update(w)
    params["stage"] = stage
    fresh = KickParams()
    for field in dataclasses.fields(KickParams):
        setattr(KICK, field.name, params.get(field.name, getattr(fresh, field.name)))
    return weights
