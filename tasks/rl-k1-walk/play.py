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
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import k1_walk
import mujoco
import numpy as np
import onnxruntime as ort
from k1_walk.env_cfg import PLAY_ANG_VEL_Z, PLAY_LIN_VEL_X, PLAY_LIN_VEL_Y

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


def _csv(text: str) -> list[str]:
    return [item for item in text.split(",") if item]


def _floats(text: str) -> np.ndarray:
    return np.array([float(item) for item in _csv(text)])


class Policy:
    """The ONNX policy plus what its metadata says about how to feed and read it."""

    def __init__(self, path: str) -> None:
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        missing = {
            "joint_names",
            "default_joint_pos",
            "action_scale",
            "observation_names",
            "action_joint_names",
            "gait_frequency",
        } - meta.keys()
        if missing:
            sys.exit(
                f"{path} has no {', '.join(sorted(missing))} metadata. Use the policy.onnx "
                "that train.py writes, not a bare export. Policies trained before the B-Human "
                "action layout (13 actions) need the play.py of their own commit."
            )
        self.input_name = self.session.get_inputs()[0].name
        self.joint_names = _csv(meta["joint_names"])
        self.default_joint_pos = _floats(meta["default_joint_pos"])
        self.action_scale = _floats(meta["action_scale"])
        self.leg_names = _csv(meta["action_joint_names"])
        index = {name: i for i, name in enumerate(self.joint_names)}
        self.leg_default = self.default_joint_pos[[index[name] for name in self.leg_names]]
        self.leg_action_limit = float(meta.get("leg_action_limit", "2.0"))
        self.gait_frequency = float(meta["gait_frequency"])
        self.gait_frequency_limit = float(meta.get("gait_frequency_limit", "0.5"))
        self.terms = _csv(meta["observation_names"])
        n = len(self.terms)
        self.scales = _floats(meta.get("observation_terms_scale", ",".join(["1"] * n)))
        self.history = [int(h) for h in _floats(meta.get("observation_terms_history_length", ",".join(["0"] * n)))]
        clips = meta.get("observation_terms_clip", ",".join(["-inf;inf"] * n))
        self.clips = [tuple(float(v) for v in clip.split(";")) for clip in clips.split(",")]
        self.obs_size = self.session.get_inputs()[0].shape[-1]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: obs[None].astype(np.float32)})
        return out[0][0].astype(np.float64)


class K1:
    """The K1 scene from the training config, compiled for plain MuJoCo."""

    def __init__(self, task: str) -> None:
        from mjlab.scene import Scene
        from mjlab.tasks.registry import load_env_cfg

        cfg = load_env_cfg(task, play=True)
        cfg.scene.num_envs = 1
        scene = Scene(cfg.scene, "cpu")
        self.model = scene.compile()
        cfg.sim.mujoco.apply(self.model)
        self.decimation = cfg.decimation
        self.data = mujoco.MjData(self.model)
        self.reset()

    def reset(self) -> None:
        if self.model.nkey:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def joint_name(self, joint) -> str:
        return joint.name.split("/")[-1]

    def joint(self, name: str):
        for candidate in (f"robot/{name}", name):
            try:
                return self.model.joint(candidate)
            except KeyError:
                pass
        raise KeyError(f"joint {name} is not in the model")


class Controller:
    """Builds observations the way mjlab does and turns actions into position targets.

    Mirrors k1_walk.gait: legs = default + clip(action, +-2) rad within the joint
    limits; step frequency = 1.5 Hz + clip(action, +-0.5), or 0 when the command is
    all zero (standing), which stops the gait clock.
    """

    def __init__(self, k1: K1, policy: Policy, command: Command) -> None:
        self.k1, self.policy, self.command = k1, policy, command
        model = k1.model
        by_joint = {int(model.actuator_trnid[i, 0]): i for i in range(model.nu)}
        legs = [k1.joint(name) for name in policy.leg_names]
        self.qpos_adr = np.array([j.qposadr[0] for j in legs])
        self.qvel_adr = np.array([j.dofadr[0] for j in legs])
        self.leg_actuators = np.array([by_joint[j.id] for j in legs])
        self.leg_limits = np.array([j.range for j in legs])
        # Everything else (arms, head) holds its default pose.
        held = [k1.joint(name) for name in policy.joint_names if name not in policy.leg_names]
        self.held_actuators = np.array([by_joint[j.id] for j in held])
        index = {name: i for i, name in enumerate(policy.joint_names)}
        self.held_targets = policy.default_joint_pos[[index[k1.joint_name(j)] for j in held]]
        self.trunk = model.body("robot/Trunk").id
        self.gyro = model.sensor("robot/imu_ang_vel")
        self.reset()

    def reset(self) -> None:
        self.last_action = np.zeros(len(self.policy.leg_names) + 1)  # clipped, as the robot used it
        self.phase = 0.0
        self.frequency = 0.0
        self.buffers = [deque(maxlen=h) if h > 0 else None for h in self.policy.history]
        self.k1.data.ctrl[self.leg_actuators] = self.policy.leg_default
        self.k1.data.ctrl[self.held_actuators] = self.held_targets

    def standing(self) -> bool:
        return bool(np.all(self.command.get() == 0.0))

    def term(self, name: str) -> np.ndarray:
        data = self.k1.data
        if name == "base_ang_vel":
            return data.sensordata[self.gyro.adr[0] : self.gyro.adr[0] + 3].copy()
        if name == "projected_gravity":
            return data.xmat[self.trunk].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        if name == "joint_pos":
            return data.qpos[self.qpos_adr] - self.policy.leg_default
        if name == "joint_vel":
            return data.qvel[self.qvel_adr].copy()
        if name == "actions":
            return self.last_action.copy()
        if name == "command":
            return self.command.get()
        if name == "gait":
            if self.frequency <= 1.0e-8:
                return np.zeros(2)
            angle = 2.0 * np.pi * self.phase
            return np.array([np.cos(angle), np.sin(angle)])
        raise KeyError(f"play.py does not know the observation term '{name}', add it to Controller.term")

    def observation(self) -> np.ndarray:
        parts = []
        for i, name in enumerate(self.policy.terms):
            value = np.clip(self.term(name) * self.policy.scales[i], *self.policy.clips[i])
            buffer = self.buffers[i]
            if buffer is None:
                parts.append(value)
                continue
            if not buffer:  # mjlab fills a fresh history with the first value
                buffer.extend([value] * buffer.maxlen)
            buffer.append(value)
            parts.append(np.concatenate(buffer))
        obs = np.concatenate(parts)
        if obs.shape[0] != self.policy.obs_size:
            sys.exit(f"built {obs.shape[0]} observations, the policy wants {self.policy.obs_size}")
        return obs

    def act(self, action: np.ndarray) -> None:
        p = self.policy
        legs = np.clip(action[:-1], -p.leg_action_limit, p.leg_action_limit)
        offset = float(np.clip(action[-1], -p.gait_frequency_limit, p.gait_frequency_limit))
        self.last_action = np.append(legs, offset)
        targets = np.clip(p.leg_default + p.action_scale * legs, self.leg_limits[:, 0], self.leg_limits[:, 1])
        self.k1.data.ctrl[self.leg_actuators] = targets
        self.k1.data.ctrl[self.held_actuators] = self.held_targets
        # The gait clock moves on right after the policy acts, as in k1_walk.gait.GaitAction.
        self.frequency = 0.0 if self.standing() else p.gait_frequency + offset
        self.phase = (self.phase + self.k1.model.opt.timestep * self.k1.decimation * self.frequency) % 1.0

    def step(self) -> None:
        self.act(self.policy(self.observation()))
        for _ in range(self.k1.decimation):
            mujoco.mj_step(self.k1.model, self.k1.data)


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


def run_viewer(k1: K1, ctrl: Controller) -> None:
    import mujoco.viewer

    dt = k1.model.opt.timestep * k1.decimation
    threading.Thread(target=ctrl.command.read_stdin, daemon=True).start()
    with mujoco.viewer.launch_passive(k1.model, k1.data, key_callback=ctrl.command.on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = ctrl.trunk
        viewer.cam.distance = 2.5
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
