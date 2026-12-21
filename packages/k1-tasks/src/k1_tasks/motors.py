"""K1 motors for the get-up and kick tasks: the walk's motors.py with other PD gains.

Torque limits, torque-speed curves, armature and the parallel-ankle scaling are the
walk's (k1_walk/motors.py, on advice from B-Human's K1 developer). Only the PD
gains change per task.
"""

from __future__ import annotations

import dataclasses
import re

from k1_walk import motors as walk_motors
from k1_walk.motors import (
    ANKLE_PITCH_SCALE,
    ANKLE_ROLL_SCALE,
    MOTORS,
    K1EntityCfg,
    MotorActuatorCfg,
    initialize_torque_speed_limits,
)
from mjlab.entity.entity import EntityArticulationInfoCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg

ANKLES = {".*_Ankle_Pitch": ANKLE_PITCH_SCALE, ".*_Ankle_Roll": ANKLE_ROLL_SCALE}


def with_gains(gains: dict[str, tuple[float, float]]) -> tuple[dict, dict[str, tuple[float, float]]]:
    """MOTORS with these (stiffness, damping) for the robot, and the robot gains.

    In simulation the ankle damping is scaled like every other ankle value except the
    stiffness (the parallel-ankle trick); the real robot gets the gains as given.
    """
    motors, robot = {}, {}
    for pattern, motor in MOTORS.items():
        kp, kd = gains[pattern]
        robot[pattern] = (kp, kd)
        motors[pattern] = dataclasses.replace(motor, stiffness=kp, damping=kd * ANKLES.get(pattern, 1.0))
    return motors, robot


def articulation(base: EntityArticulationInfoCfg, motors: dict) -> EntityArticulationInfoCfg:
    """booster_mjlab's K1 articulation with one MotorActuatorCfg per motor group."""
    template = base.actuators[0]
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
        for pattern, motor in motors.items()
    )
    return dataclasses.replace(base, actuators=actuators)


def use_k1_motors(cfg: ManagerBasedRlEnvCfg, motors: dict) -> None:
    robot = cfg.scene.entities["robot"]
    assert robot.articulation is not None
    fields = {f.name: getattr(robot, f.name) for f in dataclasses.fields(robot)}
    fields["articulation"] = articulation(robot.articulation, motors)
    cfg.scene.entities["robot"] = K1EntityCfg(**fields)
    cfg.events["torque_speed_limits"] = EventTermCfg(mode="startup", func=initialize_torque_speed_limits)


def robot_gains(joint_names: list[str], robot: dict[str, tuple[float, float]]) -> tuple[list, list]:
    """Real-robot PD gains in ``joint_names`` order."""
    kp, kd = [], []
    for name in joint_names:
        p, d = next(v for pattern, v in robot.items() if re.fullmatch(pattern, name))
        kp.append(p)
        kd.append(d)
    return kp, kd


__all__ = ["robot_gains", "use_k1_motors", "walk_motors", "with_gains"]
