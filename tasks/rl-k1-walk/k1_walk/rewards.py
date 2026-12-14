"""Reward terms that booster_mjlab does not have.

The idea comes from B-Human's IsaacGymRL K1 environment (``feet_distance``), which
keeps the feet apart so the policy never learns to cross or brush its legs. That
matters for soccer: crossed legs trip over each other and over the ball.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def feet_too_close(
    env: ManagerBasedRlEnv,
    min_distance: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize the sideways gap between the two feet falling below ``min_distance`` (m).

    The gap is measured along the robot's lateral axis (yaw frame), so stepping one
    foot ahead of the other is free; only narrowing the stance is penalized. Returns
    the shortfall in metres, zero when the feet are far enough apart.
    """
    asset: Entity = env.scene[asset_cfg.name]
    feet = asset.data.site_pos_w[:, asset_cfg.site_ids, :]  # [B, 2, 3], left then right
    offset_w = feet[:, 0, :] - feet[:, 1, :]
    offset_b = quat_apply_inverse(yaw_quat(asset.data.root_link_quat_w), offset_w)
    lateral = offset_b[:, 1]  # positive when the left foot is to the left of the right
    return torch.clamp(min_distance - lateral, min=0.0)


def base_height_l2(
    env: ManagerBasedRlEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Squared error of the trunk height above the lower foot sole (B-Human's ``base_height``).

    Measured from the lower sole rather than from z = 0 so that it means the same on
    rough terrain. Keeps the policy from crouching, which it otherwise does when told
    to stand.
    """
    asset: Entity = env.scene[asset_cfg.name]
    soles_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, 2]
    height = asset.data.root_link_pos_w[:, 2] - soles_z.min(dim=1).values
    return torch.square(height - target_height)
