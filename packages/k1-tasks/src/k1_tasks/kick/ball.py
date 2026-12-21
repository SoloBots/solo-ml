"""The ball: a size-5-ish RoboCup ball as a free MuJoCo sphere.

B-Human's K1_Ball.yaml: radius 0.095 m, mass 0.29 kg, both +-0.01 (radius
randomization is not ported). Their kick rewards assume B-Human's ball model from
the robot code, where a rolling ball slows down at 0.3 m/s^2 (``ball_friction``;
a kick for distance d needs v = sqrt(2 * 0.3 * d)). Here the rolling friction is
set so that the simulated ball does the same, instead of IsaacGym's damping.
"""

from __future__ import annotations

import mujoco
from mjlab.entity import EntityCfg

RADIUS = 0.095
MASS = 0.29
BALL_FRICTION = 0.3  # m/s^2, B-Human's ball_friction
GRAVITY = 9.81
# Rolling resistance torque mu_r * m * g slows a solid sphere (I = 2/5 m r^2) at
# a = mu_r * g / (1.4 r). For a = BALL_FRICTION:
ROLLING_FRICTION = BALL_FRICTION * 1.4 * RADIUS / GRAVITY


def ball_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="ball")
    body.add_freejoint(name="ball_joint")
    body.add_geom(
        name="ball_collision",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(RADIUS, 0.0, 0.0),
        mass=MASS,
        rgba=(0.95, 0.95, 0.95, 1.0),
        condim=6,
        friction=(1.0, 0.005, ROLLING_FRICTION),
        priority=1,
    )
    return spec


def ball_cfg() -> EntityCfg:
    return EntityCfg(spec_fn=ball_spec, init_state=EntityCfg.InitialStateCfg(pos=(1.0, 0.0, RADIUS + 0.02)))
