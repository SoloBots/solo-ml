"""B-Human's K1 get-up keyframes (IsaacGymRL envs/K1_Stand_Up.yaml, Apache-2.0).

One table per side: lying on the front and lying on the back. Each has 7 keyframes;
the policy is rewarded for following the motion that interpolates between them,
not for copying it exactly (the weights below decide how much each joint group and
the torso count in each phase). The values are copied unchanged.

Joint order (22, the K1's and B-Human's):
head yaw, head pitch,
left shoulder pitch, shoulder roll, elbow pitch, elbow yaw, then the right arm,
left hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll, then the right leg.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GetUpMotion:
    poses: tuple[tuple[float, ...], ...]
    """22 joint angles (rad) per keyframe."""
    torso: tuple[tuple[float, float], ...]
    """Torso (roll, pitch) in rad from the gravity direction, per keyframe."""
    torso_weight: tuple[float, ...]
    arm_weight: tuple[float, ...]
    leg_weight: tuple[float, ...]
    min_height: tuple[float, ...]
    """Trunk height above the ground (m) the robot should at least reach."""
    time: tuple[float, ...]
    """Seconds to move into each keyframe (at speed 1; training plays it 1.5-2x faster)."""
    ankle_yaw_hip_roll_weights: tuple[tuple[float, float, float, float], ...]
    """Extra weights for hip roll, hip yaw, ankle pitch, ankle roll."""
    arm_vel_penalty: tuple[float, ...]
    feet_slip_jump_penalty: tuple[bool, ...]
    extra_balance_penalty: tuple[bool, ...]


FRONT = GetUpMotion(
    poses=(
        (0.0, 0.0,
         0.4, -1.40, 0.0, 0.0,
         0.4, 1.40, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0,
         1.2, -1.40, 0.0, -2.25,
         1.2, 1.40, 0.0, 2.25,
         0.0, 0.35, 0.0, 0.0, 0.0, 0.0,
         0.0, -0.35, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0,
         0.174, -1.40, 0.0, -2.25,
         0.174, 1.40, 0.0, 2.25,
         -0.3, 0.35, 0.0, 0.0, 0.0, 0.0,
         -0.3, -0.35, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0,
         -1.57, -1.40, 0.0, -1.50,
         -1.57, 1.40, 0.0, 1.50,
         -2.96, 0.35, 0.0, 2.23, -0.8, 0.0,
         -2.96, -0.35, 0.0, 2.23, -0.8, 0.0),
        (0.0, -0.35,
         -1.57, -1.40, 0.0, 0.0,
         -1.57, 1.40, 0.0, 0.0,
         -2.96, 0.35, 0.0, 2.23, -0.08, 0.0,
         -2.96, -0.35, 0.0, 2.23, -0.08, 0.0),
        (0.0, -0.35,
         -1.22, -1.40, 0.0, 0.0,
         -1.22, 1.40, 0.0, 0.0,
         -2.27, 0.35, 0.0, 2.23, -0.35, 0.0,
         -2.27, -0.35, 0.0, 2.23, -0.35, 0.0),
        (0.0, 0.0,
         0.0, -1.40, 1.57, 0.0,
         0.0, 1.40, 1.57, 0.0,
         -0.71, 0.35, 0.0, 0.80, -0.26, 0.0,
         -0.71, -0.35, 0.0, 0.80, -0.26, 0.0),
    ),
    torso=((0.0, 1.57), (0.0, 1.6), (0.0, 1.6), (0.0, 1.6), (0.0, 0.96), (0.0, 0.61), (0.0, 0.0)),
    torso_weight=(0.1, 0.1, 0.1, 0.1, 0.5, 1.0, 1.0),
    arm_weight=(1.0, 1.0, 0.25, 0.25, 0.5, 0.5, 0.25),
    leg_weight=(0.5, 0.5, 0.5, 1.0, 1.0, 0.25, 0.5),
    min_height=(0.05, 0.05, 0.1, 0.26, 0.26, 0.26, 0.5),
    time=(1.0, 1.0, 0.5, 1.0, 0.5, 0.25, 1.0),
    ankle_yaw_hip_roll_weights=(
        (1, 1, 1, 1),
        (1, 1, 1, 1),
        (1, 1, 1, 0.25),
        (1, 1, 0.5, 0.25),
        (0.25, 1, 0.25, 0.25),
        (0.1, 1, 0.1, 0.25),
        (0.1, 1, 0.1, 0.25),
    ),
    arm_vel_penalty=(5, 5, 1, 1, 1, 1, 1),
    feet_slip_jump_penalty=(False, False, False, True, True, True, True),
    extra_balance_penalty=(False, False, False, False, False, True, True),
)  # fmt: skip

BACK = GetUpMotion(
    poses=(
        (0.0, 0.35,
         0.0, -1.40, 0.0, 0.0,
         0.0, 1.40, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.35,
         0.0, 1.40, 1.57, -1.57,
         0.0, -1.40, 1.57, 1.57,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.35,
         0.0, 1.40, 1.57, -1.57,
         0.0, -1.40, 1.57, 1.57,
         -1.31, 0.0, 0.0, 2.10, 0.0, 0.0,
         -1.31, 0.0, 0.0, 2.10, 0.0, 0.0),
        (0.0, 0.35,
         -0.87, 1.40, 1.57, -1.57,
         -0.87, -1.40, 1.57, 1.57,
         0.0, 0.0, 0.0, 2.10, 0.3, 0.0,
         0.0, 0.0, 0.0, 2.10, 0.3, 0.0),
        (0.0, 0.35,
         -0.87, 1.40, 1.57, -1.57,
         -0.87, -1.40, 1.57, 1.57,
         1.92, 0.0, 0.0, 1.4, -0.52, 0.0,
         1.92, 0.0, 0.0, 1.4, -0.52, 0.0),
        (0.0, 0.35,
         -0.87, 1.40, 1.57, 0.0,
         -0.87, -1.40, 1.57, 0.0,
         1.57, 0.0, 0.0, 0.78, -0.52, 0.0,
         1.57, 0.0, 0.0, 0.78, -0.52, 0.0),
        (0.0, 0.0,
         0.0, -1.40, 1.57, 0.0,
         0.0, 1.40, 1.57, 0.0,
         -0.71, 0.0, 0.0, 0.80, -0.26, 0.0,
         -0.71, 0.0, 0.0, 0.80, -0.26, 0.0),
    ),
    torso=((0.0, -1.57), (0.0, -1.57), (0.0, -1.57), (0.0, -2.00), (0.0, -2.44), (0.0, -1.57), (0.0, 0.0)),
    torso_weight=(0.1, 0.1, 0.1, 0.1, 0.5, 1.0, 1.0),
    arm_weight=(1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25),
    leg_weight=(0.5, 0.5, 0.5, 0.5, 0.5, 0.25, 0.5),
    min_height=(0.05, 0.05, 0.05, 0.15, 0.3, 0.32, 0.5),
    time=(1.0, 1.5, 0.5, 0.5, 0.75, 0.75, 1.0),
    ankle_yaw_hip_roll_weights=(
        (1, 1, 1, 1),
        (1, 1, 1, 1),
        (1, 1, 0.25, 0.25),
        (0.1, 1, 0.1, 0.25),
        (0.1, 1, 0.1, 0.25),
        (0.1, 1, 0.1, 0.25),
        (0.1, 1, 0.1, 0.25),
    ),
    arm_vel_penalty=(5, 5, 1, 1, 1, 1, 1),
    feet_slip_jump_penalty=(False, False, False, True, True, True, True),
    extra_balance_penalty=(False, False, False, False, True, True, True),
)  # fmt: skip

MOTIONS = {"front": FRONT, "back": BACK}


class MotionTables:
    """The tables of the chosen sides as tensors, indexed [side, keyframe, ...]."""

    def __init__(self, sides: tuple[str, ...], device: str):
        motions = [MOTIONS[s] for s in sides]
        counts = {len(m.poses) for m in motions}
        if len(counts) != 1:
            raise ValueError("all get-up motions need the same number of keyframes")
        self.num_keyframes = counts.pop()

        def t(field: str, dtype=torch.float32) -> torch.Tensor:
            return torch.tensor([getattr(m, field) for m in motions], dtype=dtype, device=device)

        # Joints then torso (roll, pitch): 24 values per keyframe.
        self.poses = torch.cat((t("poses"), t("torso")), dim=-1)
        self.time = t("time")
        self.end_time = torch.cumsum(self.time, dim=-1)
        """Time at which each keyframe is reached."""
        self.total_time = self.end_time[:, -1]
        self.torso_weight = t("torso_weight")
        self.arm_weight = t("arm_weight")
        self.leg_weight = t("leg_weight")
        self.min_height = t("min_height")
        self.ankle_yaw_hip_roll_weights = t("ankle_yaw_hip_roll_weights")
        self.arm_vel_penalty = t("arm_vel_penalty")
        self.feet_slip_jump_penalty = t("feet_slip_jump_penalty", torch.bool)
        self.extra_balance_penalty = t("extra_balance_penalty", torch.bool)
