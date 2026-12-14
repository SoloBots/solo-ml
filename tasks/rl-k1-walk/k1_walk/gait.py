"""A gait clock that makes the feet take turns (B-Human's K1 walk, Apache-2.0).

Without it PPO happily learns to shuffle or hop with both feet together: the
velocity rewards do not care which foot moves. B-Human's IsaacGymRL walk (from
Booster Gym) gives the policy a clock, ``cos/sin(2 pi phase)``, and rewards lifting
the left foot around phase 0.25 and the right foot around 0.75 (their
``feet_swing``, weight 3). That fixes the rhythm, not the motion, so it is no style
prior like AMP or motion imitation.

Differences from B-Human: the step frequency is fixed (they let the policy add
+-0.5 Hz through a 13th action), and the swing reward also needs the other foot on
the ground, so hopping (both feet up in both windows) earns nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# B-Human's K1 values: target_frequence 1.5 Hz, swing_period 0.2 (of a cycle).
GAIT_FREQUENCY = 1.5
SWING_FRACTION = 0.2
# Below this |v_xy| + |wz| the robot should stand: the clock stops and reads (0, 0).
# Low, so that slow walking (see commands.py) still steps with the clock.
WALK_THRESHOLD = 0.03
LEFT_SWING_PHASE = 0.25
RIGHT_SWING_PHASE = 0.75


def is_walking(twist: torch.Tensor) -> torch.Tensor:
    """Whether a (vx, vy, wz) command asks the robot to move."""
    return (torch.norm(twist[..., :2], dim=-1) + torch.abs(twist[..., 2])) > WALK_THRESHOLD


def clock(phase: torch.Tensor, walking: torch.Tensor) -> torch.Tensor:
    """The policy's view of the clock: (cos, sin) of the phase, zero while standing."""
    angle = 2.0 * math.pi * phase
    return torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1) * walking.unsqueeze(-1)


class GaitClock(CommandTerm):
    """Keeps a phase in [0, 1) per env that runs at GAIT_FREQUENCY while walking."""

    cfg: GaitClockCfg

    def __init__(self, cfg: GaitClockCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self.walking = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return clock(self.phase, self.walking)

    def compute(self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        super().compute(dt, env_ids)
        twist = self._env.command_manager.get_command(self.cfg.twist_command_name)
        assert twist is not None
        if env_ids is None:
            self._log_falls()
        self.walking = is_walking(twist)
        if env_ids is None:  # per-step update; on reset dt is 0 anyway
            step = torch.as_tensor(dt, device=self.device) * GAIT_FREQUENCY
            self.phase = torch.where(self.walking, torch.fmod(self.phase + step, 1.0), self.phase)

    def _log_falls(self) -> None:
        """Falls per second per robot, split by standing and walking, as MLflow metrics.

        Runs after this step's terminations, while ``walking`` still holds the command
        the robot was following when it fell.
        """
        fell = self._env.reset_terminated
        per_s = 1.0 / self._env.step_dt
        log = self._env.extras.setdefault("log", {})
        for name, mask in (("standing", ~self.walking), ("walking", self.walking)):
            count = mask.sum()
            if count > 0:
                log[f"Metrics/falls_per_s_{name}"] = (fell & mask).sum() / count * per_s

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Only on reset (the resampling time is infinite): start each episode at a random phase.
        self.phase[env_ids] = torch.rand(len(env_ids), device=self.device)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        pass

    def _update_metrics(self) -> None:
        pass


@dataclass(kw_only=True)
class GaitClockCfg(CommandTermCfg):
    twist_command_name: str = "twist"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: ManagerBasedRlEnv) -> GaitClock:
        return GaitClock(self, env)


def feet_swing(env: ManagerBasedRlEnv, command_name: str, sensor_name: str) -> torch.Tensor:
    """1 while the foot whose turn it is is in the air and the other one is on the ground.

    Left foot's turn: phase within SWING_FRACTION / 2 of 0.25, right foot's: of 0.75.
    Zero while standing.
    """
    gait = env.command_manager.get_term(command_name)
    assert isinstance(gait, GaitClock)
    found = env.scene[sensor_name].data.found
    assert found is not None
    contact = found > 0  # [B, 2]: left, right
    half = 0.5 * SWING_FRACTION
    left_turn = torch.abs(gait.phase - LEFT_SWING_PHASE) < half
    right_turn = torch.abs(gait.phase - RIGHT_SWING_PHASE) < half
    left_ok = left_turn & ~contact[:, 0] & contact[:, 1]
    right_ok = right_turn & ~contact[:, 1] & contact[:, 0]
    return (left_ok | right_ok).float() * gait.walking.float()
