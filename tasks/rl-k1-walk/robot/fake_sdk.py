"""A stand-in for ``booster_robotics_sdk_python`` backed by the training K1 in MuJoCo.

For rehearsing check_rates.py and deploy.py on a PC (``--fake-robot``), with the
task's environment (``uv run python robot/deploy.py policy.onnx --fake-robot``). It
provides only what k1_sdk.py uses, and it is no model of Booster's firmware:

* ``low_state`` at the simulation rate (200 Hz), joints in SDK order, IMU rpy (Z-Y-X)
  and gyro from the trunk IMU site.
* ``joint_ctrl`` in CUSTOM mode: every motor runs the sent PD law
  ``kp (q - q_meas) + kd (dq - dq_meas) + tau`` (the model's position actuators get
  the sent gains, tau goes in as a joint force). The ankles are serial joints here,
  so this tests the message plumbing, not Booster's parallel-ankle conversion.
* PREP: the robot hangs on an invisible gantry (base pinned) and holds its pose.
  DAMPING: all joints get kd = 1 and nothing else, the base is free.
* ``K1_FAKE_GANTRY=1`` keeps the base pinned in every mode, like a robot hanging in
  a gantry for its first run. Without it the base is free in CUSTOM mode, and a
  policy that cannot balance makes the robot tip over (and deploy.py stop it).
"""

from __future__ import annotations

import enum
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from k1_sdk import SDK_JOINTS

TASK = "Solo-K1-Walk-Flat"
GANTRY = os.environ.get("K1_FAKE_GANTRY", "") not in ("", "0")


class RobotMode(enum.IntEnum):
    kUnknown = -1
    kDamping = 0
    kPrepare = 1
    kWalking = 2
    kCustom = 3
    kSoccer = 4


class LowCmdType(enum.IntEnum):
    PARALLEL = 0
    SERIAL = 1


kJointCntK1 = len(SDK_JOINTS)


class MotorCmd:
    def __init__(self) -> None:
        self.mode = 0
        self.q = self.dq = self.tau = self.kp = self.kd = self.weight = 0.0


class LowCmd:
    def __init__(self) -> None:
        self.cmd_type = LowCmdType.PARALLEL
        self.motor_cmd: list[MotorCmd] = []

    def resize_motor_cmd(self, size: int) -> None:
        self.motor_cmd = [MotorCmd() for _ in range(size)]

    def motor_cmd_at(self, index: int) -> MotorCmd:
        return self.motor_cmd[index]

    def motor_cmd_size(self) -> int:
        return len(self.motor_cmd)


class _Sim:
    """The K1 in plain MuJoCo, stepped in real time on its own thread."""

    def __init__(self) -> None:
        import mujoco

        from play import K1

        self.mujoco = mujoco
        self.k1 = K1(TASK)
        model = self.k1.model
        self.dt = model.opt.timestep
        joints = [self.k1.joint(name) for name in SDK_JOINTS]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.dadr = np.array([j.dofadr[0] for j in joints])
        by_joint = {int(model.actuator_trnid[i, 0]): i for i in range(model.nu)}
        self.act = np.array([by_joint[j.id] for j in joints])
        self.base_gain = model.actuator_gainprm[self.act, 0].copy()
        model.actuator_ctrllimited[self.act] = 0  # ctrl carries torque too (see _set_pd)
        self.base_bias = model.actuator_biasprm[self.act, :3].copy()
        self.trunk = model.body("robot/Trunk").id
        self.gyro = model.sensor("robot/imu_ang_vel")
        self.acc = model.sensor("robot/imu_lin_acc")
        self.base_pose = self.k1.data.qpos[:7].copy()
        self.hold = self.k1.data.qpos[self.qadr].copy()
        self.mode = RobotMode.kPrepare
        self.cmd: LowCmd | None = None
        self.handlers: list = []
        self.lock = threading.Lock()
        self.running = True
        self.min_height = float(self.k1.data.qpos[2])
        self.custom_start: np.ndarray | None = None
        self.thread = threading.Thread(target=self._loop, name="fake_k1", daemon=True)
        self.thread.start()

    def _set_pd(self, kp, kd, q, tau) -> None:
        # The feedforward torque goes into the same actuator as the PD law, so the motor's
        # torque-speed limit (play.K1.step) bounds the sum, as Booster's current cap would:
        # force = gain * ctrl - kp * q_meas - kd * dq_meas with gain * ctrl = kp * q + tau.
        model, data = self.k1.model, self.k1.data
        kp = np.broadcast_to(np.asarray(kp, dtype=float), self.act.shape)
        tau = np.broadcast_to(np.asarray(tau, dtype=float), self.act.shape)
        gain = np.where(kp > 0, kp, 1.0)
        model.actuator_gainprm[self.act, 0] = gain
        model.actuator_biasprm[self.act, 0] = 0.0
        model.actuator_biasprm[self.act, 1] = -kp
        model.actuator_biasprm[self.act, 2] = -kd
        data.ctrl[self.act] = (kp * q + tau) / gain

    def _apply(self) -> None:
        data = self.k1.data
        with self.lock:
            mode, cmd = self.mode, self.cmd
        if mode == RobotMode.kCustom and cmd is not None and cmd.cmd_type == LowCmdType.SERIAL:
            m = cmd.motor_cmd
            kp = np.array([c.kp for c in m])
            kd = np.array([c.kd for c in m])
            q = np.array([c.q for c in m])
            dq = np.array([c.dq for c in m])
            tau = np.array([c.tau for c in m]) + kd * dq
            self._set_pd(kp, kd, q, tau)
        elif mode == RobotMode.kDamping:
            self._set_pd(np.zeros(len(self.act)), np.ones(len(self.act)), np.zeros(len(self.act)), 0.0)
        else:  # PREP and anything else: hold the pose on the gantry
            self._set_pd(self.base_gain, -self.base_bias[:, 2], self.hold, 0.0)
        if GANTRY or mode not in (RobotMode.kCustom, RobotMode.kDamping):
            data.qpos[:7] = self.base_pose
            data.qvel[:6] = 0.0

    def _state(self):
        data = self.k1.data
        w, x, y, z = data.xquat[self.trunk]
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        motors = [
            SimpleNamespace(
                q=float(data.qpos[a]),
                dq=float(data.qvel[d]),
                ddq=0.0,
                tau_est=float(data.actuator_force[u]),
                temperature=40,
                lost=0,
                reserve=[0, round(1.0 / self.dt)],
                mode=0,
            )
            for a, d, u in zip(self.qadr, self.dadr, self.act)
        ]
        imu = SimpleNamespace(
            rpy=[float(roll), float(pitch), float(yaw)],
            gyro=data.sensordata[self.gyro.adr[0] : self.gyro.adr[0] + 3].tolist(),
            acc=data.sensordata[self.acc.adr[0] : self.acc.adr[0] + 3].tolist(),
        )
        return SimpleNamespace(imu_state=imu, motor_state_serial=motors, motor_state_parallel=[])

    def _loop(self) -> None:
        start = time.monotonic()
        steps = 0
        while self.running:
            ahead = start + steps * self.dt - time.monotonic()
            if ahead > 0:
                time.sleep(ahead)
            self._apply()
            self.k1.step()
            steps += 1
            if self.mode == RobotMode.kCustom:
                self.min_height = min(self.min_height, float(self.k1.data.qpos[2]))
            state = self._state()
            for handler in list(self.handlers):
                handler(state)

    def change_mode(self, mode) -> None:
        with self.lock:
            if mode == RobotMode.kPrepare and self.mode != RobotMode.kPrepare:
                self.base_pose = self.k1.data.qpos[:7].copy()
                self.hold = self.k1.data.qpos[self.qadr].copy()
            if mode == RobotMode.kCustom:
                self.custom_start = self.k1.data.qpos[:3].copy()
            self.mode = RobotMode(mode)
        print(f"[fake K1] mode -> {RobotMode(mode).name}", flush=True)

    def summary(self) -> str:
        data = self.k1.data
        moved = "" if self.custom_start is None else f", moved {np.round(data.qpos[:2] - self.custom_start[:2], 2)} m"
        return (
            f"[fake K1] mode {self.mode.name}, trunk height now {data.qpos[2]:.3f} m, "
            f"lowest in CUSTOM {self.min_height:.3f} m{moved}"
        )


_sim: _Sim | None = None


def _get_sim() -> _Sim:
    if _sim is None:
        raise RuntimeError("call ChannelFactory.Instance().Init first")
    return _sim


class ChannelFactory:
    _instance: ChannelFactory | None = None

    @classmethod
    def Instance(cls) -> ChannelFactory:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def Init(self, domain_id: int, network_interface: str = "") -> None:
        global _sim
        if _sim is None:
            _sim = _Sim()


class B1LowStateSubscriber:
    def __init__(self, handler) -> None:
        self.handler = handler

    def InitChannel(self) -> None:
        _get_sim().handlers.append(self.handler)

    def CloseChannel(self) -> None:
        sim = _get_sim()
        if self.handler in sim.handlers:
            sim.handlers.remove(self.handler)


class B1LowCmdPublisher:
    def InitChannel(self) -> None:
        pass

    def Write(self, msg: LowCmd) -> bool:
        copy = LowCmd()
        copy.cmd_type = msg.cmd_type
        copy.motor_cmd = [MotorCmd() for _ in msg.motor_cmd]
        for dst, src in zip(copy.motor_cmd, msg.motor_cmd):
            dst.__dict__.update(src.__dict__)
        sim = _get_sim()
        with sim.lock:
            sim.cmd = copy
        return True

    def CloseChannel(self) -> None:
        pass


class B1LocoClient:
    def Init(self) -> None:
        pass

    def ChangeMode(self, mode) -> None:
        _get_sim().change_mode(mode)


def shutdown() -> None:
    if _sim is not None:
        _sim.running = False
        _sim.thread.join(timeout=1.0)
        print(_sim.summary(), flush=True)
