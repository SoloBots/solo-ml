"""Observation terms of the get-up task that mjlab does not have."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from k1_tasks.getup.state import NUM_REFERENCE, getup_state

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _ready(env: ManagerBasedRlEnv) -> bool:
    # mjlab builds the observation manager before the termination manager that holds
    # the state, and asks every term for its shape then: answer with zeros.
    return hasattr(env, "termination_manager")


def progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    """How far along the get-up motion is, 0 to 1 (B-Human's gait_process)."""
    if not _ready(env):
        return torch.zeros(env.num_envs, 1, device=env.device)
    return getup_state(env).progress.clamp(0.0, 1.0).unsqueeze(-1)


def reference(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The reference joints and torso roll/pitch (critic only)."""
    if not _ready(env):
        return torch.zeros(env.num_envs, NUM_REFERENCE, device=env.device)
    return getup_state(env).target[:, :-1]


def base_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    if not _ready(env):
        return torch.zeros(env.num_envs, 1, device=env.device)
    # Read the robot, not the state's cache, which is stale right after a reset.
    return env.scene["robot"].data.root_link_pos_w[:, 2:3]
