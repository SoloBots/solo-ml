"""The policy's actions and the gait clock, as in B-Human's K1 walk (IsaacGymRL, Apache-2.0).

The policy outputs 13 numbers: 12 leg joint targets and a step frequency.

* Legs: target = default pose + action, in radians (B-Human's ``action_scale`` 1),
  with the action clipped to +-2 and the target to the joint limits.
* Frequency: 1.5 Hz + the action clipped to +-0.5 Hz. A robot told to stand has
  frequency 0, so its clock stops.

The clock is a phase in [0, 1) that the policy sees as ``cos/sin(2 pi phase)``
(zero while standing). The left foot should swing around phase 0.25 and the right
one around 0.75 (``feet_swing`` in rewards.py). Without it PPO learns to shuffle
with both feet together. The clock fixes the rhythm, not the motion, so it is no
style prior like AMP or motion imitation.

Arms and head are not the policy's business: they hold their default pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from k1_walk.commands import WalkCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# B-Human K1.yaml: target_frequence, action_frequence_limit, clip_actions, swing_period.
GAIT_FREQUENCY = 1.5
FREQUENCY_LIMIT = 0.5
LEG_ACTION_LIMIT = 2.0
SWING_FRACTION = 0.2
LEFT_SWING_PHASE = 0.25
RIGHT_SWING_PHASE = 0.75


class LegAction(JointPositionAction):
    """Leg joint targets: default + clip(action, +-2) rad, then clipped to the joint limits."""

    cfg: LegActionCfg

    def __init__(self, cfg: LegActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        limits = self._entity.data.joint_pos_limits[:, self._target_ids]
        self._lower, self._upper = limits[..., 0], limits[..., 1]
        self.clipped = torch.zeros_like(self._raw_actions)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self.clipped = actions.clamp(-LEG_ACTION_LIMIT, LEG_ACTION_LIMIT)
        target = self.clipped * self._scale + self._offset
        self._processed_actions = torch.maximum(torch.minimum(target, self._upper), self._lower)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        self.clipped[env_ids] = 0.0


@dataclass(kw_only=True)
class LegActionCfg(JointPositionActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> LegAction:
        return LegAction(self, env)


class GaitAction(ActionTerm):
    """The 13th action: step frequency offset. Also runs the gait clock.

    The phase moves on right after the policy acts, before physics, as in B-Human's
    step(), so this step's rewards and the next observation see the new phase.
    """

    cfg: GaitActionCfg

    def __init__(self, cfg: GaitActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._raw = torch.zeros(self.num_envs, 1, device=self.device)
        self.clipped = torch.zeros(self.num_envs, 1, device=self.device)
        self.frequency = torch.zeros(self.num_envs, device=self.device)
        self.phase = torch.rand(self.num_envs, device=self.device)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    @property
    def walking(self) -> torch.Tensor:
        return self.frequency > 1.0e-8

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions
        self.clipped = actions.clamp(-FREQUENCY_LIMIT, FREQUENCY_LIMIT)
        command = self._env.command_manager.get_term(self.cfg.command_name)
        assert isinstance(command, WalkCommand)
        self.frequency = torch.where(command.still, 0.0, GAIT_FREQUENCY + self.clipped[:, 0])
        self.phase = torch.fmod(self.phase + self._env.step_dt * self.frequency, 1.0)

    def apply_actions(self) -> None:
        pass

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw[env_ids] = 0.0
        self.clipped[env_ids] = 0.0
        self.frequency[env_ids] = 0.0
        self.phase[env_ids] = torch.rand_like(self.phase[env_ids])

    def swinging(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Whether it is the left / right foot's turn to be in the air."""
        half = 0.5 * SWING_FRACTION
        left = (torch.abs(self.phase - LEFT_SWING_PHASE) < half) & self.walking
        right = (torch.abs(self.phase - RIGHT_SWING_PHASE) < half) & self.walking
        return left, right


@dataclass(kw_only=True)
class GaitActionCfg(ActionTermCfg):
    entity_name: str = "robot"
    command_name: str = "twist"

    def build(self, env: ManagerBasedRlEnv) -> GaitAction:
        return GaitAction(self, env)


class HoldPoseAction(ActionTerm):
    """No action of its own: keeps the given joints (arms, head) at their default pose."""

    cfg: HoldPoseActionCfg

    def __init__(self, cfg: HoldPoseActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        ids, _ = self._entity.find_joints_by_actuator_names(cfg.actuator_names)
        self._ids = torch.tensor(ids, device=self.device, dtype=torch.long)
        self._raw = torch.zeros(self.num_envs, 0, device=self.device)

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        pass

    def apply_actions(self) -> None:
        data = self._entity.data
        target = data.default_joint_pos[:, self._ids] - data.encoder_bias[:, self._ids]
        self._entity.set_joint_position_target(target, joint_ids=self._ids)


@dataclass(kw_only=True)
class HoldPoseActionCfg(ActionTermCfg):
    entity_name: str = "robot"
    actuator_names: tuple[str, ...] = ()

    def build(self, env: ManagerBasedRlEnv) -> HoldPoseAction:
        return HoldPoseAction(self, env)


def gait_term(env: ManagerBasedRlEnv, action_name: str = "gait") -> GaitAction:
    term = env.action_manager.get_term(action_name)
    assert isinstance(term, GaitAction)
    return term


def clock(phase: torch.Tensor, walking: torch.Tensor) -> torch.Tensor:
    angle = 2.0 * math.pi * phase
    return torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1) * walking.unsqueeze(-1).float()


# Observation terms.


def gait_clock(env: ManagerBasedRlEnv, action_name: str = "gait") -> torch.Tensor:
    """cos/sin of the gait phase, zero while standing."""
    gait = gait_term(env, action_name)
    return clock(gait.phase, gait.walking)


def clipped_actions(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The last actions as the robot used them: legs clipped to +-2, frequency to +-0.5."""
    legs = env.action_manager.get_term("joint_pos")
    assert isinstance(legs, LegAction)
    return torch.cat((legs.clipped, gait_term(env).clipped), dim=-1)
