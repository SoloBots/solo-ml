"""Runs a trained K1 walking policy in plain MuJoCo and lets you steer it.

This is a sim-to-sim check: training ran in MuJoCo Warp on the GPU, here the policy
drives the same robot model in plain CPU MuJoCo with an ONNX runtime, the way a
deployment would. Everything the policy needs (which joints it drives, default pose,
observation layout and history, gait frequency) is read from the metadata in
``policy.onnx``. The policy drives the 12 leg joints and the step frequency, the arms
and head hold their default pose.

    uv run python play.py path/to/policy.onnx              # viewer, steer with the keyboard
    uv run python play.py policy.onnx --cmd 0.5 0 0        # start walking forward at 0.5 m/s
    uv run python play.py policy.onnx --headless --cmd 0.5 0 0 --seconds 10
    uv run python play.py policy.onnx --mjlab-task Solo-K1-Walk-Rough --cmd 0.5 0 0   # rough terrain

Keys in the viewer (the terminal works too: type ``vx vy wz`` and Enter):

    Up / Down      forward / backward speed  +-0.1 m/s
    , / .          sideways speed (left / right)  +-0.1 m/s
    Left / Right   turn left / right  +-0.1 rad/s
    Home           stand (all zero; any non-zero command walks, even 0.01 m/s)
    Backspace      put the robot back at the start (MuJoCo's own reset)

On macOS the viewer needs ``uv run mjpython play.py ...``.
"""

from __future__ import annotations

import argparse
import re
import sys
import threading
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

import k1_walk
from k1_walk import motors
from k1_walk.env_cfg import PLAY_ANG_VEL_Z, PLAY_LIN_VEL_X, PLAY_LIN_VEL_Y
from policy_runtime import K1_LEG_LIMITS, STEP_DT, Policy, Sensors, Walker

# GLFW key codes, as MuJoCo's viewer reports them.
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_HOME = 265, 264, 263, 262, 268
KEY_COMMA, KEY_PERIOD = 44, 46
STEP = 0.1
RANGES = np.array([PLAY_LIN_VEL_X, PLAY_LIN_VEL_Y, PLAY_ANG_VEL_Z])


@dataclass
class Command:
    """The velocity command (vx m/s, vy m/s, wz rad/s), shared with the input threads."""

    value: np.ndarray = field(default_factory=lambda: np.zeros(3))
    lock: threading.Lock = field(default_factory=threading.Lock)

    def set(self, value) -> None:
        with self.lock:
            # Rounded so that stepping back to zero gives exactly zero: an all-zero
            # command means "stand", which stops the gait clock.
            self.value = np.round(np.clip(np.asarray(value, dtype=float), RANGES[:, 0], RANGES[:, 1]), 3) + 0.0
        vx, vy, wz = self.value
        print(f"command: vx {vx:+.2f} m/s  vy {vy:+.2f} m/s  wz {wz:+.2f} rad/s", flush=True)

    def add(self, index: int, delta: float) -> None:
        value = self.get()
        value[index] += delta
        self.set(value)

    def get(self) -> np.ndarray:
        with self.lock:
            return self.value.copy()

    def on_key(self, key: int) -> None:
        moves = {
            KEY_UP: (0, STEP),
            KEY_DOWN: (0, -STEP),
            KEY_COMMA: (1, STEP),
            KEY_PERIOD: (1, -STEP),
            KEY_LEFT: (2, STEP),
            KEY_RIGHT: (2, -STEP),
        }
        if key in moves:
            self.add(*moves[key])
        elif key == KEY_HOME:
            self.set(np.zeros(3))

    def read_stdin(self) -> None:
        for line in sys.stdin:
            try:
                values = [float(v) for v in line.split()]
            except ValueError:
                values = []
            if len(values) == 3:
                self.set(values)
            elif line.strip():
                print("type three numbers: vx vy wz", flush=True)


class K1:
    """The K1 scene from the training config, compiled for plain MuJoCo.

    With more than one robot (play_many.py) the extra ones are copies of the training
    robot named robot1, robot2, ..., placed at ``positions`` (x, y). ``terrain_seed`` makes
    rough terrain the same every time.
    """

    def __init__(
        self,
        task: str,
        positions: list[tuple[float, float]] | None = None,
        terrain_seed: int | None = None,
    ) -> None:
        import copy
        import dataclasses

        from mjlab.scene import Scene
        from mjlab.tasks.registry import load_env_cfg

        cfg = load_env_cfg(task, play=True)
        cfg.scene.num_envs = 1
        if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
            cfg.scene.terrain.terrain_generator.seed = terrain_seed
        robot_cfg = cfg.scene.entities["robot"]
        height = robot_cfg.init_state.pos[2]
        for i, (x, y) in enumerate(positions or []):
            robot = robot_cfg if i == 0 else copy.deepcopy(robot_cfg)
            robot.init_state = dataclasses.replace(robot.init_state, pos=(x, y, height))
            cfg.scene.entities["robot" if i == 0 else f"robot{i}"] = robot
        scene = Scene(cfg.scene, "cpu")
        self.model = scene.compile()
        cfg.sim.mujoco.apply(self.model)
        # On rough terrain, start above the highest bump instead of inside it.
        if scene.terrain is not None and scene.terrain.terrain_origins is not None:
            lift = float(scene.terrain.terrain_origins[..., 2].max())
            for joint in np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
                self.model.key_qpos[:, self.model.jnt_qposadr[joint] + 2] += lift
        self.decimation = cfg.decimation
        self.data = mujoco.MjData(self.model)
        self._bind_torque_curves(cfg.scene.entities["robot"])
        self.reset()

    def _bind_torque_curves(self, robot_cfg) -> None:
        """The motors' torque-speed curves, as in training (k1_walk/motors.py)."""
        params = {}
        for actuator in robot_cfg.articulation.actuators:
            if isinstance(actuator, motors.MotorActuatorCfg):
                for pattern in actuator.target_names_expr:
                    params[pattern] = motors.curve_params(actuator.motor)
        model = self.model
        self.curve_act, rows = [], []
        for i in range(model.nu):
            name = self.joint_name(model.joint(int(model.actuator_trnid[i, 0])))
            match = [p for p in params if re.fullmatch(p, name)]
            if match:
                self.curve_act.append(i)
                rows.append(params[match[0]])
        self.curve_act = np.array(self.curve_act, dtype=int)
        self.curve_dof = model.jnt_dofadr[model.actuator_trnid[self.curve_act, 0]]
        self.curve = np.array(rows).T if rows else None

    def step(self) -> None:
        """One physics step, with the torque limits for the current joint speeds."""
        if self.curve is not None:
            lower, upper = motors.effort_range(self.data.qvel[self.curve_dof], *self.curve, np.where)
            self.model.actuator_forcerange[self.curve_act, 0] = lower
            self.model.actuator_forcerange[self.curve_act, 1] = upper
        mujoco.mj_step(self.model, self.data)

    def reset(self) -> None:
        if self.model.nkey:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def joint_name(self, joint) -> str:
        return joint.name.split("/")[-1]

    def joint(self, name: str, prefix: str = "robot"):
        for candidate in (f"{prefix}/{name}", name):
            try:
                return self.model.joint(candidate)
            except KeyError:
                pass
        raise KeyError(f"joint {name} is not in the model")


class Controller:
    """Feeds the simulated K1's sensors to policy_runtime.Walker and applies its targets.

    The observation building and action handling live in policy_runtime.py, which the
    real robot (robot/deploy.py) uses as well.
    """

    def __init__(self, k1: K1, policy: Policy, command: Command, prefix: str = "robot") -> None:
        self.k1, self.policy, self.command = k1, policy, command
        model = k1.model
        by_joint = {int(model.actuator_trnid[i, 0]): i for i in range(model.nu)}
        legs = [k1.joint(name, prefix) for name in policy.leg_names]
        self.qpos_adr = np.array([j.qposadr[0] for j in legs])
        self.qvel_adr = np.array([j.dofadr[0] for j in legs])
        self.leg_actuators = np.array([by_joint[j.id] for j in legs])
        leg_limits = np.array([j.range for j in legs])
        self._check_runtime_constants(leg_limits)
        self.walker = Walker(policy, leg_limits, k1.model.opt.timestep * k1.decimation)
        # Everything else (arms, head) holds its default pose.
        held = [k1.joint(name, prefix) for name in policy.held_names]
        self.held_actuators = np.array([by_joint[j.id] for j in held])
        self.held_targets = policy.held_default
        self.trunk = model.body(f"{prefix}/Trunk").id
        self.gyro = model.sensor(f"{prefix}/imu_ang_vel")
        self.reset()

    def _check_runtime_constants(self, leg_limits: np.ndarray) -> None:
        """The robot has no MuJoCo model, so policy_runtime keeps copies: check them here."""
        dt = self.k1.model.opt.timestep * self.k1.decimation
        if abs(dt - STEP_DT) > 1e-9:
            print(f"warning: policy step is {dt} s, policy_runtime.STEP_DT says {STEP_DT} s", flush=True)
        copied = np.array([K1_LEG_LIMITS[name] for name in self.policy.leg_names])
        if not np.allclose(copied, leg_limits, atol=1e-6):
            print("warning: the model's leg joint limits differ from policy_runtime.K1_LEG_LIMITS", flush=True)

    def reset(self) -> None:
        self.walker.reset()
        self.k1.data.ctrl[self.leg_actuators] = self.policy.leg_default
        self.k1.data.ctrl[self.held_actuators] = self.held_targets

    def sensors(self) -> Sensors:
        data = self.k1.data
        return Sensors(
            gyro=data.sensordata[self.gyro.adr[0] : self.gyro.adr[0] + 3].copy(),
            projected_gravity=data.xmat[self.trunk].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0]),
            leg_pos=data.qpos[self.qpos_adr].copy(),
            leg_vel=data.qvel[self.qvel_adr].copy(),
        )

    def act(self) -> None:
        """One policy step: read the sensors, run the policy, set the joint targets."""
        targets = self.walker.step(self.sensors(), self.command.get())
        self.k1.data.ctrl[self.leg_actuators] = targets
        self.k1.data.ctrl[self.held_actuators] = self.held_targets

    def step(self) -> None:
        self.act()
        for _ in range(self.k1.decimation):
            self.k1.step()


def run_headless(k1: K1, ctrl: Controller, seconds: float) -> None:
    start = k1.data.qpos[:3].copy()
    dt = k1.model.opt.timestep * k1.decimation
    steps = int(seconds / dt)
    for _ in range(steps):
        ctrl.step()
        if k1.data.qpos[2] < 0.25:
            print(f"fell after {k1.data.time:.2f} s")
            sys.exit(1)
    moved = k1.data.qpos[:3] - start
    vx, vy, wz = ctrl.command.get()
    print(
        f"walked {seconds:.1f} s without falling, moved x {moved[0]:+.2f} m, y {moved[1]:+.2f} m "
        f"(asked for {vx * seconds:+.2f} / {vy * seconds:+.2f} m before turning, wz {wz:+.2f})"
    )


def plain_rendering(viewer) -> None:
    """Shadows, reflections and the skybox off: they cost the most drawing time and make
    the camera lag (Q, R and Y in the viewer turn them back on)."""
    for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_SKYBOX):
        viewer.user_scn.flags[flag] = 0


def run_viewer(k1: K1, ctrl: Controller) -> None:
    import mujoco.viewer

    dt = k1.model.opt.timestep * k1.decimation
    threading.Thread(target=ctrl.command.read_stdin, daemon=True).start()
    with mujoco.viewer.launch_passive(k1.model, k1.data, key_callback=ctrl.command.on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = ctrl.trunk
        viewer.cam.distance = 2.5
        plain_rendering(viewer)
        # Keep simulated time in step with the wall clock. If drawing a frame takes
        # longer than a policy step (software OpenGL, e.g. under WSL), run several
        # policy steps per frame instead of slowing the robot down.
        start_wall, start_sim = time.perf_counter(), k1.data.time
        last_time = k1.data.time
        while viewer.is_running():
            with viewer.lock():
                if k1.data.time < last_time:  # Backspace in the viewer reset the sim
                    ctrl.reset()
                    start_wall, start_sim = time.perf_counter(), k1.data.time
                behind = (time.perf_counter() - start_wall) - (k1.data.time - start_sim)
                if behind > 0.25:  # too far behind (window dragged, ...): skip ahead
                    start_wall += behind
                    behind = 0.0
                for _ in range(max(1, int(behind / dt))):
                    ctrl.step()
                last_time = k1.data.time
            viewer.sync()
            ahead = (k1.data.time - start_sim) - (time.perf_counter() - start_wall)
            if ahead > 0:
                time.sleep(ahead)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", help="policy.onnx from a training run")
    parser.add_argument("--mjlab-task", default="Solo-K1-Walk-Flat", choices=sorted(k1_walk.TASKS))
    parser.add_argument("--cmd", nargs=3, type=float, default=(0.0, 0.0, 0.0), metavar=("VX", "VY", "WZ"))
    parser.add_argument("--headless", action="store_true", help="no viewer: walk for --seconds and report")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    policy = Policy(args.policy)
    k1 = K1(args.mjlab_task)
    command = Command()
    command.set(args.cmd)
    ctrl = Controller(k1, policy, command)
    print(f"MuJoCo {mujoco.__version__}, policy step {k1.model.opt.timestep * k1.decimation * 1000:.0f} ms")
    if args.headless:
        run_headless(k1, ctrl, args.seconds)
    else:
        run_viewer(k1, ctrl)


if __name__ == "__main__":
    main()
