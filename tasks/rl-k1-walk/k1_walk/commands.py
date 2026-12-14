"""Velocity commands sampled the way B-Human's K1 walk does (IsaacGymRL, Apache-2.0).

Every 8-12 s each robot gets a new (vx, vy, wz), uniform in x [-1, 2] m/s,
y [-1, 1] m/s and yaw [-1.5, 1.5] rad/s. Of those, 10 % are told to stand still
(exactly zero) and 10 % of the rest to walk slowly: the command keeps its
direction but its length is rescaled to between 0.001 and 0.2. No heading
control and no curriculum, unlike booster_mjlab.

``still`` marks the robots told to stand. The gait clock stops for them and some
rewards (tracking, hip roll) treat them differently, as in B-Human's code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class WalkCommand(CommandTerm):
    cfg: WalkCommandCfg

    def __init__(self, cfg: WalkCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.twist = torch.zeros(self.num_envs, 3, device=self.device)
        self.still = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.slow = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._low = torch.tensor([r[0] for r in cfg.ranges()], device=self.device)
        self._high = torch.tensor([r[1] for r in cfg.ranges()], device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.twist

    def set(self, twist: torch.Tensor) -> None:
        """Overrides the command for every env (for evaluation scripts)."""
        self.twist[:] = twist
        self.still[:] = torch.all(twist == 0.0, dim=-1)
        self.slow[:] = False

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        twist = self._low + (self._high - self._low) * torch.rand(n, 3, device=self.device)
        still = torch.rand(n, device=self.device) < self.cfg.still_proportion
        slow = ~still & (torch.rand(n, device=self.device) < self.cfg.slow_proportion)
        target = 0.001 + (self.cfg.slow_walk_range - 0.001) * torch.rand(n, 1, device=self.device)
        twist = torch.where(slow.unsqueeze(-1), twist * target / (twist.norm(dim=-1, keepdim=True) + 1e-8), twist)
        twist[still] = 0.0
        self.twist[env_ids] = twist
        self.still[env_ids] = still
        self.slow[env_ids] = slow

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        pass

    def _update_metrics(self) -> None:
        pass


@dataclass(kw_only=True)
class WalkCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    resampling_time_range: tuple[float, float] = (8.0, 12.0)
    lin_vel_x: tuple[float, float] = (-1.0, 2.0)
    lin_vel_y: tuple[float, float] = (-1.0, 1.0)
    ang_vel_z: tuple[float, float] = (-1.5, 1.5)
    still_proportion: float = 0.1
    slow_proportion: float = 0.1
    slow_walk_range: float = 0.2

    def ranges(self) -> tuple[tuple[float, float], ...]:
        return (self.lin_vel_x, self.lin_vel_y, self.ang_vel_z)

    def build(self, env: ManagerBasedRlEnv) -> WalkCommand:
        return WalkCommand(self, env)
