"""Left/right mirroring of observations and actions for PPO's symmetry augmentation.

Every transition is also trained on in its mirrored form, which gives a symmetric
gait with fewer samples. B-Human mirrors the same way for their symmetry loss
(utils/runner_history_symmetry.py). Mirroring swaps the legs, flips the sign of
the roll and yaw joints and of sideways and turning motion, and shifts the gait
phase by half a cycle, which flips the sign of (cos, sin).

The observation layout is read from the environment, term by term, so adding or
reordering terms in env_cfg.py only needs an entry in ``_TERM_MIRRORS``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from tensordict import TensorDict

# Leg joints in policy order: hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle
# roll, first left then right. Roll and yaw change sign in the mirror.
_LEG_SIGNS = torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0, -1.0])


def _legs(x: torch.Tensor) -> torch.Tensor:
    signs = _LEG_SIGNS.to(x.device)
    left, right = x[..., :6], x[..., 6:12]
    return torch.cat((right * signs, left * signs, x[..., 12:]), dim=-1)


def _signs(*signs: float) -> Callable[[torch.Tensor], torch.Tensor]:
    def apply(x: torch.Tensor) -> torch.Tensor:
        return x * x.new_tensor(signs)

    return apply


def _swap_feet(x: torch.Tensor) -> torch.Tensor:
    """Per-foot values [left..., right...] -> [right..., left...]."""
    half = x.shape[-1] // 2
    return torch.cat((x[..., half:], x[..., :half]), dim=-1)


_TERM_MIRRORS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "projected_gravity": _signs(1.0, -1.0, 1.0),
    "base_ang_vel": _signs(-1.0, 1.0, -1.0),
    "base_lin_vel": _signs(1.0, -1.0, 1.0),
    "joint_pos": _legs,
    "joint_vel": _legs,
    "actions": _legs,  # 12 legs + frequency, which stays
    "command": _signs(1.0, -1.0, -1.0),
    "gait": lambda x: -x,
    "base_height": lambda x: x,
    "foot_height": _swap_feet,
    "foot_contact": _swap_feet,
}


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    return _legs(actions)


def mirror_group(env, group: str, obs: torch.Tensor) -> torch.Tensor:
    manager = env.unwrapped.observation_manager
    names = manager.active_terms[group]
    dims = manager.group_obs_term_dim[group]
    parts, start = [], 0
    for name, dim in zip(names, dims, strict=True):
        size = int(torch.tensor(dim).prod())
        history = max(manager.get_term_cfg(group, name).history_length, 1)
        if name not in _TERM_MIRRORS:
            raise KeyError(f"symmetry.py does not know how to mirror the observation term '{name}'")
        block = obs[:, start : start + size].reshape(obs.shape[0], history, size // history)
        parts.append(_TERM_MIRRORS[name](block).reshape(obs.shape[0], size))
        start += size
    assert start == obs.shape[1], f"{group}: mirrored {start} of {obs.shape[1]} observations"
    return torch.cat(parts, dim=-1)


def augment_symmetries(env, obs: TensorDict | None, actions: torch.Tensor | None):
    if obs is not None:
        groups = {key: torch.cat((obs[key], mirror_group(env, key, obs[key]))) for key in obs.keys()}  # noqa: SIM118 (TensorDict)
        obs = TensorDict(groups, batch_size=(obs.batch_size[0] * 2,))
    if actions is not None:
        actions = torch.cat((actions, mirror_actions(actions)))
    return obs, actions
