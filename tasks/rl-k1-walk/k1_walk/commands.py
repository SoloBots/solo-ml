"""Velocity commands with a share of slow ones (B-Human's ``slow_proportion``).

Commands are drawn evenly from about +-1 m/s, so speeds below 0.2 m/s hardly ever
come up and the policy never learns to walk slowly. B-Human gives 10 % of their
robots commands within +-0.2 (``slow_walk_range``); this does the same.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from booster_mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

SLOW_LIN_VEL = 0.2  # m/s, each of vx and vy
SLOW_ANG_VEL = 0.3  # rad/s


class SlowAndFastVelocityCommand(UniformVelocityCommand):
    cfg: SlowAndFastVelocityCommandCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        r = torch.rand(len(env_ids), device=self.device)
        slow = env_ids[(r < self.cfg.rel_slow_envs) & ~self.is_standing_env[env_ids]]
        if len(slow) == 0:
            return
        n = len(slow)
        cmd = torch.empty(n, 3, device=self.device)
        cmd[:, 0].uniform_(-SLOW_LIN_VEL, SLOW_LIN_VEL)
        cmd[:, 1].uniform_(-SLOW_LIN_VEL, SLOW_LIN_VEL)
        cmd[:, 2].uniform_(-SLOW_ANG_VEL, SLOW_ANG_VEL)
        self.vel_command_b[slow] = cmd
        self.vel_command_w[slow] = cmd
        # Heading, world-frame and forward-only envs rewrite the command; slow ones don't.
        self.is_heading_env[slow] = False
        self.is_world_env[slow] = False
        self.is_forward_env[slow] = False


@dataclass(kw_only=True)
class SlowAndFastVelocityCommandCfg(UniformVelocityCommandCfg):
    rel_slow_envs: float = 0.1
    """Share of (non-standing) resamples that get a slow command."""

    @classmethod
    def from_cfg(cls, cfg: UniformVelocityCommandCfg, **changes) -> SlowAndFastVelocityCommandCfg:
        values = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init}
        return cls(**values, **changes)

    def build(self, env) -> SlowAndFastVelocityCommand:
        return SlowAndFastVelocityCommand(self, env)
