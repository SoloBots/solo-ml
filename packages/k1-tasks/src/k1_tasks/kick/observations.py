"""What the kick policy knows about the ball and the request, with B-Human's noise.

``ball`` is one term so that the direction noise is the same in all its parts. Its
13 values (B-Human's order, without their constant 0):

* ball x, y (m, x 0.1) relative to the point between the soles, in the trunk's yaw
  frame, 0-2 steps late; noise grows with distance (std 3 cm near, up to 2 m / 35 cm
  at 10 m)
* requested direction relative to the trunk / pi
* strong request, inaccurate kick allowed, deviation allowed (0/1)
* ball velocity x, y (m/s, x 0.1), noisy and scaled by a random 0-2
* sin and cos of the requested direction
* ball speed the requested distance needs (x 0.1)
* the previous step's ball x, y (x 0.1)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from k1_tasks.kick import ball as ball_model
from k1_tasks.kick.params import KICK
from k1_tasks.kick.state import kick_state

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

BALL_DIMS = 13
NOISE_DISTANCE = (0.5, 10.0)  # noise.ball_pos_noise_scale_range


def _ready(env: ManagerBasedRlEnv) -> bool:
    # The observation manager is built before the termination manager holding the
    # state, and asks for shapes then.
    return hasattr(env, "termination_manager")


def _position_noise(rel: torch.Tensor) -> torch.Tensor:
    lo, hi = NOISE_DISTANCE
    ratio = ((rel.abs() - lo) / (hi - lo)).clamp(0.0, 1.0)
    x_lo, x_hi = KICK.ball_pos_noise_x
    y_lo, y_hi = KICK.ball_pos_noise_y
    std = torch.stack((x_lo + (x_hi - x_lo) * ratio[:, 0], y_lo + (y_hi - y_lo) * ratio[:, 1]), dim=-1)
    return torch.randn_like(rel) * std


def ball(env: ManagerBasedRlEnv, noisy: bool = True) -> torch.Tensor:
    if not _ready(env):
        return torch.zeros(env.num_envs, BALL_DIMS, device=env.device)
    state = kick_state(env)
    if KICK.walk_only:
        # Stage 0 (B-Human's walk start for the kick): the velocity command takes the
        # ball's place, x and y (m/s, x 0.1) where the ball is, the turn rate / pi
        # where the requested direction is; the rest is 0.
        twist = state.command().twist
        values = torch.zeros(env.num_envs, BALL_DIMS, device=env.device)
        values[:, :2] = twist[:, :2] * 0.1
        values[:, 2] = twist[:, 2] / math.pi
        return values
    rel, last_rel, vel = state.ball_rel, state.last_ball_rel, state.ball_vel_rel
    direction = state.direction_angle_current
    expected = torch.sqrt(2.0 * ball_model.BALL_FRICTION * state.range)
    if noisy:
        noise = _position_noise(rel)
        rel, last_rel = rel + noise, last_rel + noise
        direction = direction + 0.01 * torch.randn_like(direction)
        vel = (vel + 0.01 * torch.randn_like(vel)) * 2.0 * torch.rand_like(vel)
        expected = expected + 0.05 * torch.randn_like(expected)
    return torch.cat(
        (
            rel * 0.1,
            (direction / math.pi).unsqueeze(-1),
            state.strong.float().unsqueeze(-1),
            state.inaccurate.unsqueeze(-1),
            state.allow_deviation.float().unsqueeze(-1),
            vel * 0.1,
            torch.sin(direction).unsqueeze(-1),
            torch.cos(direction).unsqueeze(-1),
            expected.unsqueeze(-1) * 0.1,
            last_rel * 0.1,
        ),
        dim=-1,
    )


def kick_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Critic only: B-Human's inside_kick_pose_counter and ball_close_to_kick_pose."""
    if not _ready(env):
        return torch.zeros(env.num_envs, 2, device=env.device)
    state = kick_state(env)
    return torch.stack((state.inside_kick_pose_counter, state.close_to_kick_pose), dim=-1)


def base_height(env: ManagerBasedRlEnv) -> torch.Tensor:
    if not _ready(env):
        return torch.zeros(env.num_envs, 1, device=env.device)
    return kick_state(env).base_height.unsqueeze(-1)
