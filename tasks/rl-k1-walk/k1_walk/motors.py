"""K1 motors: Booster's torque limits, speed-dependent torque curves and the ankle trick.

Advice from B-Human's K1 developer (December 2026), which replaces the torque
clipping of B-Human's IsaacGymRL K1.yaml (he says those numbers were wrong):

* The peak torques that Booster published (see MOTORS) are the real limits: the
  motors could do more, but Booster's firmware caps the current. ``tau_est`` in
  low_state is the torque before that cap, so it can read far higher.
* Above standstill the torque falls with speed along the motor's torque-speed
  curve: from ``low_effort_limit`` through an anchor point to 0 at
  ``velocity_limit``. The curve values are his, fitted to Encos' (the motor
  maker's) curves and clipped to Booster's limits.
* The hip pitch gets 30 Nm instead of Booster's 40: with 50 Nm his policies put
  hip pitch motors into a short protect mode. Training at 30 Nm cost no quality.
* The real ankle is a parallel linkage of two E4310 motors that the firmware maps
  to serial pitch/roll joints. In simulation the serial ankle pitch gets every
  motor value times 1.4 and the ankle roll times 0.4 (Booster's ratios from
  booster_train), except the stiffness. Without it the real ankles shake, e.g.
  when the robot is held while it wants to walk. The real robot gets the unscaled
  gains (ROBOT_ANKLE_GAINS); the scaled ones stay in simulation.

The torque-speed update follows his booster_mjlab version (torque_speed.py,
derived from Team Whirlwind's Apache-2.0 booster_mjlab): before every physics
step the actuators' force range is set from the joint speeds.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import Entity, EntityCfg
from mjlab.managers.event_manager import requires_model_fields

if TYPE_CHECKING:
    from mjlab.actuator.builtin_actuator import BuiltinPositionActuator
    from mjlab.entity.entity import EntityArticulationInfoCfg
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.sim.sim import ModelBridge

LOW_SPEED_RAMP = 0.002
"""Speed (rad/s) over which the torque falls linearly from effort_limit to low_effort_limit."""


@dataclass(frozen=True, kw_only=True)
class Motor:
    """One motor kind, at the joint (after the gearbox)."""

    effort_limit: float
    """Peak torque (Nm) at standstill."""
    velocity_limit: float | None
    """Speed (rad/s) at which no torque is left, or None for a constant limit."""
    armature: float
    """Reflected rotor inertia (kg m^2)."""
    stiffness: float
    damping: float
    low_effort_limit: float | None = None
    """Torque where the curve starts, just above standstill. Defaults to effort_limit."""
    anchor_velocity: float | None = None
    anchor_effort: float | None = None
    """A point (rad/s, Nm) the curve passes through. Without one it is a quarter ellipse."""

    def scaled(self, factor: float) -> Motor:
        """Every value times ``factor`` except the stiffness (the parallel-ankle trick)."""

        def mul(x: float | None) -> float | None:
            return None if x is None else x * factor

        return dataclasses.replace(
            self,
            effort_limit=self.effort_limit * factor,
            velocity_limit=mul(self.velocity_limit),
            armature=self.armature * factor,
            damping=self.damping * factor,
            low_effort_limit=mul(self.low_effort_limit),
            anchor_velocity=mul(self.anchor_velocity),
            anchor_effort=mul(self.anchor_effort),
        )


# B-Human's K1 motor values (their booster_mjlab k1_constants.py, December 2026): peak
# torques from Booster's table, torque-speed curves fitted to Encos' curves. Armatures
# are Whirlwind's booster_mjlab values.
E4310 = Motor(
    effort_limit=30.0, velocity_limit=8.88, low_effort_limit=30.0, anchor_velocity=5.8, anchor_effort=21.7,
    armature=0.0282528, stiffness=80.0, damping=4.0,
)  # fmt: skip
"""Hip yaw, and the base of each ankle motor."""
E4315 = Motor(
    effort_limit=57.0, velocity_limit=11.94, low_effort_limit=47.9, anchor_velocity=7.8, anchor_effort=39.7,
    armature=0.0339552, stiffness=80.0, damping=4.0,
)  # fmt: skip
"""Hip roll."""
E6408 = Motor(
    effort_limit=40.0, velocity_limit=7.12, low_effort_limit=30.0, anchor_velocity=5.7, anchor_effort=29.8,
    armature=0.0478125, stiffness=80.0, damping=4.0,
)  # fmt: skip
"""Hip pitch (Booster's peak is 40 Nm; training uses HIP_PITCH_TRAINING_LIMIT)."""
E6416 = Motor(
    effort_limit=96.0, velocity_limit=12.40, low_effort_limit=49.7, anchor_velocity=8.1, anchor_effort=45.0,
    armature=0.095625, stiffness=80.0, damping=4.0,
)  # fmt: skip
"""Knee."""
R14 = Motor(
    effort_limit=14.0, velocity_limit=33.51, low_effort_limit=13.1, anchor_velocity=21.8, anchor_effort=8.4,
    armature=0.001, stiffness=10.0, damping=1.0,
)  # fmt: skip
"""Shoulders and elbows."""
HT4438 = Motor(
    effort_limit=6.0, velocity_limit=7.85, low_effort_limit=5.6, anchor_velocity=5.1, anchor_effort=3.6,
    armature=0.001, stiffness=10.0, damping=1.0,
)  # fmt: skip
"""Head (his gains 10/1; booster_mjlab's were 4/0.25)."""

HIP_PITCH_TRAINING_LIMIT = 30.0
ANKLE_PITCH_SCALE = 1.4
ANKLE_ROLL_SCALE = 0.4
ANKLE = dataclasses.replace(E4310, stiffness=50.0, damping=2.0)

MOTORS: dict[str, Motor] = {
    ".*_Hip_Pitch": dataclasses.replace(E6408, effort_limit=HIP_PITCH_TRAINING_LIMIT),
    ".*_Hip_Roll": E4315,
    ".*_Hip_Yaw": E4310,
    ".*_Knee_Pitch": E6416,
    ".*_Ankle_Pitch": ANKLE.scaled(ANKLE_PITCH_SCALE),
    ".*_Ankle_Roll": ANKLE.scaled(ANKLE_ROLL_SCALE),
    ".*_Shoulder_.*": R14,
    ".*_Elbow_.*": R14,
    "Head_.*": HT4438,
}

# PD gains for the real robot where they differ from simulation (stiffness, damping).
ROBOT_ANKLE_GAINS = {
    ".*_Ankle_Pitch": (ANKLE.stiffness, ANKLE.damping),
    ".*_Ankle_Roll": (ANKLE.stiffness, ANKLE.damping),
}


def robot_gains(joint_names: list[str], stiffness: list[float], damping: list[float]) -> tuple[list, list]:
    """The simulation's PD gains with the ankles' unscaled real-robot gains."""
    kp, kd = list(stiffness), list(damping)
    for i, name in enumerate(joint_names):
        for pattern, (p, d) in ROBOT_ANKLE_GAINS.items():
            if re.fullmatch(pattern, name):
                kp[i], kd[i] = p, d
    return kp, kd


def solve_exponent(anchor_velocity: float, anchor_effort: float, low: float, speed: float) -> float:
    """Superellipse exponent n with u^n + r^n = 1, so the curve passes through the anchor."""
    u = (anchor_velocity - LOW_SPEED_RAMP) / (speed - LOW_SPEED_RAMP)
    r = anchor_effort / low
    if not (0.0 < u < 1.0 and 0.0 < r < 1.0):
        raise ValueError(f"anchor ({anchor_velocity} rad/s, {anchor_effort} Nm) is not inside the curve")
    lo, hi = 1e-3, 1e3
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if u**mid + r**mid > 1.0 else (lo, mid)
    return 0.5 * (lo + hi)


def curve_params(motor: Motor) -> tuple[float, float, float, float]:
    """(peak, low, width, exponent) for effort_range. width is inf for a constant limit."""
    peak = motor.effort_limit
    low = peak if motor.low_effort_limit is None else motor.low_effort_limit
    if low > peak:
        raise ValueError(f"low_effort_limit {low} exceeds effort_limit {peak}")
    speed = motor.velocity_limit
    if speed is None or not math.isfinite(speed):
        return peak, peak, math.inf, 2.0
    if speed <= LOW_SPEED_RAMP:
        raise ValueError(f"velocity_limit {speed} must exceed {LOW_SPEED_RAMP}")
    if (motor.anchor_velocity is None) != (motor.anchor_effort is None):
        raise ValueError("anchor_velocity and anchor_effort go together")
    exponent = 2.0
    if motor.anchor_velocity is not None:
        exponent = solve_exponent(motor.anchor_velocity, motor.anchor_effort, low, speed)
    return peak, low, speed - LOW_SPEED_RAMP, exponent


def effort_range(velocity, peak, low, width, exponent, where):
    """(lower, upper) torque bounds; works on numpy arrays (where=np.where) and torch tensors.

    Only torque that pushes a joint further along its motion is derated. Braking torque
    keeps the full peak.
    """
    speed = abs(velocity)
    ramp = peak + (low - peak) * (speed / LOW_SPEED_RAMP)
    u = ((speed - LOW_SPEED_RAMP) / width).clip(0.0, 1.0)
    ellipse = low * (1.0 - u**exponent).clip(0.0, None) ** (1.0 / exponent)
    reduced = where(speed < LOW_SPEED_RAMP, ramp, ellipse)
    upper = where(velocity > 0, reduced, peak)
    lower = where(velocity < 0, reduced, peak)
    return -lower, upper


@dataclass(kw_only=True)
class MotorActuatorCfg(BuiltinPositionActuatorCfg):
    """MuJoCo position actuator whose force range follows ``motor``'s torque-speed curve."""

    motor: Motor


def k1_articulation(articulation: EntityArticulationInfoCfg, joint_names: list[str]) -> EntityArticulationInfoCfg:
    """booster_mjlab's K1 articulation with one MotorActuatorCfg per MOTORS entry.

    Keeps booster_mjlab's actuator delays. Every joint must match exactly one entry.
    """
    for joint in joint_names:
        if sum(bool(re.fullmatch(p, joint)) for p in MOTORS) != 1:
            raise ValueError(f"{joint} needs exactly one MOTORS entry")
    template = articulation.actuators[0]
    delays = {f.name: getattr(template, f.name) for f in dataclasses.fields(template) if f.name.startswith("delay_")}
    actuators = tuple(
        MotorActuatorCfg(
            target_names_expr=(pattern,),
            motor=motor,
            effort_limit=motor.effort_limit,
            armature=motor.armature,
            stiffness=motor.stiffness,
            damping=motor.damping,
            **delays,
        )
        for pattern, motor in MOTORS.items()
    )
    return dataclasses.replace(articulation, actuators=actuators)


class TorqueSpeedLimits:
    """Per-joint curve constants for all motor groups of an entity, updated together."""

    def __init__(self, actuators: list[BuiltinPositionActuator]) -> None:
        self.target_ids = torch.cat([a.target_ids for a in actuators])
        self.ctrl_ids = torch.cat([a.global_ctrl_ids for a in actuators])
        rows = []
        for actuator in actuators:
            assert isinstance(actuator.cfg, MotorActuatorCfg)
            rows += [curve_params(actuator.cfg.motor)] * actuator.target_ids.numel()
        params = torch.tensor(rows, device=self.target_ids.device, dtype=torch.float32)
        self.peak, self.low, self.width, self.exponent = params.unbind(-1)

    def update(self, entity: Entity, model: ModelBridge) -> None:
        velocity = entity.data.joint_vel[:, self.target_ids]
        lower, upper = effort_range(velocity, self.peak, self.low, self.width, self.exponent, torch.where)
        # Through the bridge: model expansion may replace the backing array.
        model.actuator_forcerange[:, self.ctrl_ids, :] = torch.stack((lower, upper), -1)


@dataclass
class K1EntityCfg(EntityCfg):
    """An entity that applies its motors' torque-speed curves before every physics step."""

    def build(self) -> K1Entity:
        return K1Entity(self)


class K1Entity(Entity):
    _torque_speed: TorqueSpeedLimits | None = None
    _torque_speed_model: ModelBridge | None = None

    def write_data_to_sim(self, env_ids: torch.Tensor | None = None) -> None:
        if self._torque_speed is None or self._torque_speed_model is None:
            raise RuntimeError("K1Entity needs initialize_torque_speed_limits as a startup event")
        super().write_data_to_sim(env_ids)
        self._torque_speed.update(self, self._torque_speed_model)


@requires_model_fields("actuator_forcerange")
def initialize_torque_speed_limits(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    """Binds the curves once mjlab has expanded the model's force ranges per environment."""
    del env_ids
    for entity in env.scene.entities.values():
        actuators = [a for a in entity.actuators if isinstance(a.cfg, MotorActuatorCfg)]
        if not actuators:
            continue
        if not isinstance(entity, K1Entity):
            raise TypeError("MotorActuatorCfg needs K1EntityCfg")
        entity._torque_speed = TorqueSpeedLimits(actuators)
        entity._torque_speed_model = env.sim.model
