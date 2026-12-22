"""The kick policy's actions: the walk's 12 leg targets and step frequency.

Same as the walk (k1_walk/gait.py), except that there is no "stand" command: the
gait clock always runs, at 1.5 Hz + clip(action, +-0.5) as in B-Human's kick.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from k1_walk.gait import FREQUENCY_LIMIT, GAIT_FREQUENCY, GaitAction, GaitActionCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class KickGaitAction(GaitAction):
    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions
        self.clipped = actions.clamp(-FREQUENCY_LIMIT, FREQUENCY_LIMIT)
        self.frequency = GAIT_FREQUENCY + self.clipped[:, 0]
        self.phase = torch.fmod(self.phase + self._env.step_dt * self.frequency, 1.0)


@dataclass(kw_only=True)
class KickGaitActionCfg(GaitActionCfg):
    command_name: str = ""

    def build(self, env: ManagerBasedRlEnv) -> KickGaitAction:
        return KickGaitAction(self, env)
