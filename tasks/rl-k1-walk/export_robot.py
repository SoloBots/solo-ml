"""Writes the K1 as training simulates it, for the 3D simulator (solo-core tools/sim3d).

    uv run python export_robot.py OUT_DIR

writes

* ``OUT_DIR/k1.xml``: the robot entity of the training scene, with the actuators, PD
  gains, armature, joint limits, sensors and the start pose (keyframe) training uses.
  Meshes that are only for looking at (no collision, no mass) are left out.
* ``OUT_DIR/meshes/``: the few meshes that collide (e.g. the head), from booster_mjlab.
* ``OUT_DIR/robot.toml``: what is not in the model: MuJoCo's options, the policy step
  (decimation) and each motor's torque-speed curve (k1_walk/motors.py), which training
  applies before every physics step.

The simulator only needs MuJoCo, numpy and ONNX Runtime, not mjlab or torch. Run this
again whenever the robot, its motors or the physics settings change, and commit the
result in solo-core next to the policy (``models/<name>/``).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import re
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np

import k1_walk  # registers the tasks
from k1_walk import motors

ROBOT = "robot"


def visual_only(geom) -> bool:
    return geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.contype == 0 and geom.conaffinity == 0


def strip_meshes(spec: mujoco.MjSpec) -> tuple[int, list[str]]:
    """Deletes the visual meshes and the mesh assets nothing uses any more.

    Returns how many geoms went and the files of the meshes that are left.
    """
    geoms = [g for g in spec.geoms if visual_only(g)]
    for geom in geoms:
        spec.delete(geom)
    # Collision shapes can be fitted to a mesh, so keep every mesh a geom still names.
    used = {g.meshname for g in spec.geoms if g.meshname}
    for mesh in list(spec.meshes):
        if mesh.name not in used:
            spec.delete(mesh)
    return len(geoms), [mesh.file for mesh in spec.meshes]


def mass_properties(model: mujoco.MjModel) -> np.ndarray:
    return np.concatenate([model.body_mass, model.body_inertia.ravel(), model.body_ipos.ravel()])


def torque_curves(robot_cfg, model: mujoco.MjModel) -> dict[str, dict[str, float]]:
    """Each actuated joint's (peak, low, width, exponent), as K1Entity applies them."""
    params = {}
    for actuator in robot_cfg.articulation.actuators:
        if isinstance(actuator, motors.MotorActuatorCfg):
            for pattern in actuator.target_names_expr:
                params[pattern] = motors.curve_params(actuator.motor)
    curves = {}
    for i in range(model.nu):
        joint = model.joint(int(model.actuator_trnid[i, 0])).name
        match = [p for p in params if re.fullmatch(p, joint)]
        if match:
            peak, low, width, exponent = params[match[0]]
            curves[joint] = {"peak": peak, "low": low, "width": width, "exponent": exponent}
    return curves


def toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot write {value!r} to TOML")


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return ""
    return sha.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder for k1.xml and robot.toml")
    parser.add_argument("--mjlab-task", default="Solo-K1-Walk-Flat", choices=sorted(k1_walk.TASKS))
    args = parser.parse_args()

    # mjlab must be imported before booster_mjlab's robots (circular import), so here.
    from booster_mjlab.robots.booster_k1.k1_constants import K1_XML
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(args.mjlab_task, play=True)
    robot_cfg = cfg.scene.entities[ROBOT]
    spec = robot_cfg.build().spec
    before = spec.compile()
    removed, mesh_files = strip_meshes(spec)
    model = spec.compile()
    if not np.allclose(mass_properties(before), mass_properties(model)):
        raise SystemExit("leaving out the meshes changed the robot's masses: they are not only visual")
    if model.nkey != 1:
        raise SystemExit(f"expected the start pose as the only keyframe, the model has {model.nkey}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "k1.xml").write_text(spec.to_xml())
    source = K1_XML.parent / spec.meshdir
    (args.out / spec.meshdir).mkdir(parents=True, exist_ok=True)
    for name in mesh_files:
        shutil.copyfile(source / name, args.out / spec.meshdir / name)

    physics = {
        f.name: getattr(cfg.sim.mujoco, f.name)
        for f in dataclasses.fields(cfg.sim.mujoco)
    }
    lines = [
        "# Written by solo-ml tasks/rl-k1-walk/export_robot.py: what the 3D simulator needs",
        "# besides k1.xml to simulate the K1 as training does.",
        f"mjlab_task = {toml_value(args.mjlab_task)}",
        f"solo_ml_commit = {toml_value(git_commit())}",
        f"mujoco = {toml_value(mujoco.__version__)}",
        "",
        "# One policy step is decimation physics steps (training: decimation x timestep).",
        f"decimation = {cfg.decimation}",
        "",
        "# MuJoCo options (mjlab MujocoCfg), set on the compiled model.",
        "[physics]",
        *(f"{name} = {toml_value(value)}" for name, value in physics.items()),
        "",
        "# Torque-speed curves (k1_walk/motors.py): before every physics step each actuator's",
        "# force range is set from its joint speed. width = inf means a constant limit.",
    ]
    for joint, curve in torque_curves(robot_cfg, model).items():
        lines += ["", f"[torque_curves.{joint}]", *(f"{k} = {toml_value(v)}" for k, v in curve.items())]
    (args.out / "robot.toml").write_text("\n".join(lines) + "\n")
    print(
        f"wrote {args.out / 'k1.xml'} ({model.nu} actuators, {removed} visual meshes left out, "
        f"{len(mesh_files)} collision meshes kept) and robot.toml"
    )


if __name__ == "__main__":
    main()
