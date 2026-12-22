"""The get-up policy's actions: targets for all 22 joints, as in B-Human's T1_Stand_Up.

target = default pose + clip(action, +-3) rad, then clipped to the joint limits.
The default pose is B-Human's: legs slightly bent (hip pitch -0.2, knee 0.4,
ankle pitch -0.25), arms and head at zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

ACTION_LIMIT = 3.0  # B-Human normalization.clip_actions


def clip_actions(actions: torch.Tensor) -> torch.Tensor:
    return actions.clamp(-ACTION_LIMIT, ACTION_LIMIT)


class GetUpAction(JointPositionAction):
    cfg: GetUpActionCfg

    def __init__(self, cfg: GetUpActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        limits = self._entity.data.joint_pos_limits[:, self._target_ids]
        self._lower, self._upper = limits[..., 0], limits[..., 1]
        self.clipped = torch.zeros_like(self._raw_actions)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self.clipped = clip_actions(actions)
        target = self.clipped * self._scale + self._offset
        self._processed_actions = torch.maximum(torch.minimum(target, self._upper), self._lower)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        self.clipped[env_ids] = 0.0


@dataclass(kw_only=True)
class GetUpActionCfg(JointPositionActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> GetUpAction:
        return GetUpAction(self, env)


def clipped_actions(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """The last actions as the robot used them (clipped to +-3)."""
    term = env.action_manager.get_term(action_name)
    assert isinstance(term, GetUpAction)
    return term.clipped
