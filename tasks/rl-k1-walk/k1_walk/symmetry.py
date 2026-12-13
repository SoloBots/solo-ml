"""Left/right mirroring for the walk task: booster_mjlab's, plus the gait clock.

booster_mjlab's ``augment_symmetries`` checks the exact observation sizes of its own
layout. The gait clock is the last term of both the actor and the critic
observations, so take it off, mirror the rest with their function and put the
mirrored clock back. Mirroring swaps the feet, which is the same as shifting the
phase by half a cycle: (cos, sin) -> (-cos, -sin).
"""

from __future__ import annotations

import torch
from booster_mjlab.tasks.velocity.mdp.observations import augment_symmetries as booster_augment
from tensordict import TensorDict

CLOCK_DIM = 2


def augment_symmetries(env, obs: TensorDict | None, actions: torch.Tensor | None):
    if obs is None:
        return booster_augment(env, None, actions)
    clocks = {key: obs[key][:, -CLOCK_DIM:] for key in ("actor", "critic")}
    stripped = TensorDict({key: obs[key][:, :-CLOCK_DIM] for key in ("actor", "critic")}, batch_size=obs.batch_size)
    mirrored, actions = booster_augment(env, stripped, actions)
    assert mirrored is not None
    out = {
        key: torch.cat((mirrored[key], torch.cat((clocks[key], -clocks[key]))), dim=1) for key in ("actor", "critic")
    }
    return TensorDict(out, batch_size=mirrored.batch_size), actions
