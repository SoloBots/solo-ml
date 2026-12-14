"""Reading the K1's sensors and sending joint commands with Booster's Python SDK.

The SDK (``pip install booster_robotics_sdk_python``) talks DDS directly. Its topics
are the robot's ROS 2 topics: ``rt/low_state`` is ``/low_state``
(``booster_interface/msg/LowState``) and ``rt/joint_ctrl`` is ``/joint_ctrl``
(``booster_interface/msg/LowCmd``), so ``ros2 topic hz /low_state`` sees the same data.

* ``StateReader`` only listens (``check_rates.py`` uses nothing else).
* ``Commander`` publishes joint commands from its own thread and switches robot
  modes. Its watchdog drops the robot into damping mode when the sensor data stops.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

# The K1's 22 joints in the SDK's order (JointIndexK1), named as in the training model.
# In SERIAL mode, the SDK's "crank" entries are the ankle pitch and roll joints: the
# robot converts between them and the two parallel ankle motors itself.
SDK_JOINTS = (
    "Head_Yaw",
    "Head_Pitch",
    "Left_Shoulder_Pitch",
    "Left_Shoulder_Roll",
    "Left_Elbow_Pitch",
    "Left_Elbow_Yaw",
    "Right_Shoulder_Pitch",
    "Right_Shoulder_Roll",
    "Right_Elbow_Pitch",
    "Right_Elbow_Yaw",
    "Left_Hip_Pitch",
    "Left_Hip_Roll",
    "Left_Hip_Yaw",
    "Left_Knee_Pitch",
    "Left_Ankle_Pitch",  # kCrankUpLeft
    "Left_Ankle_Roll",  # kCrankDownLeft
    "Right_Hip_Pitch",
    "Right_Hip_Roll",
    "Right_Hip_Yaw",
    "Right_Knee_Pitch",
    "Right_Ankle_Pitch",  # kCrankUpRight
    "Right_Ankle_Roll",  # kCrankDownRight
)
N_JOINTS = len(SDK_JOINTS)
ANKLES = tuple(i for i, name in enumerate(SDK_JOINTS) if "Ankle" in name)


@dataclass
class State:
    """One ``low_state`` message, joints in SDK order (serial joint space)."""

    stamp: float  # time.monotonic() when it arrived
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    rpy: np.ndarray
    gyro: np.ndarray
    acc: np.ndarray
    temperature: np.ndarray
    lost: np.ndarray
    motor_hz: np.ndarray  # MotorState.reserve[1]: each motor's own communication rate


class StateReader:
    """Subscribes to ``rt/low_state`` and keeps the newest message plus arrival times."""

    def __init__(self, sdk) -> None:
        self._lock = threading.Lock()
        self._state: State | None = None
        self.count = 0
        self.arrivals: deque[float] = deque(maxlen=5000)
        self.wrong_size = 0
        self._subscriber = sdk.B1LowStateSubscriber(self._on_state)
        self._subscriber.InitChannel()

    def _on_state(self, msg) -> None:
        now = time.monotonic()
        motors = msg.motor_state_serial
        if len(motors) != N_JOINTS:
            self.wrong_size += 1
            return
        imu = msg.imu_state
        state = State(
            stamp=now,
            q=np.array([m.q for m in motors]),
            dq=np.array([m.dq for m in motors]),
            tau=np.array([m.tau_est for m in motors]),
            rpy=np.array(imu.rpy, dtype=float),
            gyro=np.array(imu.gyro, dtype=float),
            acc=np.array(imu.acc, dtype=float),
            temperature=np.array([m.temperature for m in motors]),
            lost=np.array([m.lost for m in motors]),
            motor_hz=np.array([m.reserve[1] if len(m.reserve) > 1 else 0 for m in motors]),
        )
        with self._lock:
            self._state = state
            self.count += 1
            self.arrivals.append(now)

    def latest(self) -> State | None:
        with self._lock:
            return self._state

    def age(self) -> float:
        state = self.latest()
        return float("inf") if state is None else time.monotonic() - state.stamp

    def wait(self, timeout: float) -> State | None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            state = self.latest()
            if state is not None:
                return state
            time.sleep(0.01)
        return None

    def gaps(self, seconds: float) -> np.ndarray:
        """Times between messages (s) over the last ``seconds``."""
        with self._lock:
            times = np.array(self.arrivals)
        times = times[times >= time.monotonic() - seconds]
        return np.diff(times)

    def close(self) -> None:
        self._subscriber.CloseChannel()


class Commander:
    """Publishes joint targets on ``rt/joint_ctrl`` at a fixed rate from its own thread.

    Every joint gets a position target with the training PD gains, except the ankles
    when ``ankle_torque`` is set: like Booster's own deploy script (booster_gym), the
    ankle PD runs here in serial joint space and is sent as torque (kp = 0), so the
    robot's serial-to-parallel conversion only has to map torques, which it does
    linearly with the transposed Jacobian. That needs the high publish rate.

    The watchdog switches to damping mode when ``low_state`` stops arriving, the trunk
    tilts more than ``max_tilt``, a publish fails or, once ``expect_targets`` is set,
    when the policy stops sending targets. It runs whenever the thread publishes,
    also while deploy.py waits for Enter.
    """

    def __init__(
        self,
        sdk,
        reader: StateReader,
        kp: np.ndarray,
        kd: np.ndarray,
        ankle_torque: bool,
        ankle_torque_limit: float,
        publish_hz: float,
        state_timeout: float = 0.1,
        targets_timeout: float = 0.1,
        max_tilt: float = float("inf"),
    ) -> None:
        self.sdk, self.reader = sdk, reader
        self.kp, self.kd = np.asarray(kp, dtype=float), np.asarray(kd, dtype=float)
        self.ankle_torque, self.ankle_torque_limit = ankle_torque, ankle_torque_limit
        self.period = 1.0 / publish_hz
        self.state_timeout, self.targets_timeout = state_timeout, targets_timeout
        self.max_tilt = max_tilt
        self.publisher = sdk.B1LowCmdPublisher()
        self.publisher.InitChannel()
        self.client = sdk.B1LocoClient()
        self.client.Init()
        self.msg = sdk.LowCmd()
        self.msg.cmd_type = sdk.LowCmdType.SERIAL
        self.msg.resize_motor_cmd(N_JOINTS)
        self.motors = [self.msg.motor_cmd_at(i) for i in range(N_JOINTS)]
        self._lock = threading.Lock()
        self._targets: np.ndarray | None = None
        self._targets_stamp = 0.0
        self.expect_targets = False
        self.fault: str | None = None
        self._mode_lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self.sent = 0
        self.late = 0

    # Targets ----------------------------------------------------------------

    def set_targets(self, targets: np.ndarray) -> None:
        with self._lock:
            self._targets = np.asarray(targets, dtype=float).copy()
            self._targets_stamp = time.monotonic()

    def _fill(self, targets: np.ndarray, state) -> None:
        for i, motor in enumerate(self.motors):
            motor.q = float(targets[i])
            motor.dq = 0.0
            motor.tau = 0.0
            motor.kp = float(self.kp[i])
            motor.kd = float(self.kd[i])
            motor.weight = 0.0
        if self.ankle_torque:
            for i in ANKLES:
                tau = self.kp[i] * (targets[i] - state.q[i])
                motor = self.motors[i]
                motor.q = float(state.q[i])
                motor.kp = 0.0
                motor.tau = float(np.clip(tau, -self.ankle_torque_limit, self.ankle_torque_limit))

    def publish_once(self) -> None:
        with self._lock:
            targets = self._targets
        state = self.reader.latest()
        if targets is None or state is None:
            raise RuntimeError("publish_once needs targets and a low_state")
        self._fill(targets, state)
        if self.publisher.Write(self.msg) is False:
            raise RuntimeError("joint_ctrl publish failed")
        self.sent += 1

    # Thread -----------------------------------------------------------------

    def start(self) -> None:
        if self._targets is None:
            raise RuntimeError("set_targets before start")
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="joint_ctrl", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        next_time = time.monotonic()
        while self._running:
            now = time.monotonic()
            if now < next_time:
                time.sleep(min(next_time - now, 0.001))
                continue
            if now - next_time > self.period:
                self.late += 1
                next_time = now  # do not try to catch up with a burst
            next_time += self.period
            if self.fault == "stopping":
                # PREP handover in progress: keep sending the last command whatever the
                # sensors do. release() falls back to DAMPING if PREP fails.
                self._publish_last()
                continue
            age = self.reader.age()
            if age > self.state_timeout:
                if self.emergency(f"no low_state for {age * 1000:.0f} ms"):
                    return
                continue
            tilt = float(np.abs(self.reader.latest().rpy[:2]).max())
            if tilt > self.max_tilt:
                if self.emergency(f"trunk tilted {tilt:.2f} rad (> {self.max_tilt})"):
                    return
                continue
            if self.expect_targets:
                with self._lock:
                    stale = now - self._targets_stamp
                if stale > self.targets_timeout:
                    if self.emergency(f"the policy sent no targets for {stale * 1000:.0f} ms"):
                        return
                    continue
            try:
                self.publish_once()
            except Exception as error:  # noqa: BLE001 - any publish problem stops the robot
                if self.emergency(f"{type(error).__name__}: {error}"):
                    return
                continue

    def _publish_last(self) -> None:
        try:
            self.publisher.Write(self.msg)
            self.sent += 1
        except Exception as error:  # noqa: BLE001 - release() decides what happens next
            print(f"joint_ctrl publish failed during the PREP handover: {error}", flush=True)

    def stop_publishing(self) -> None:
        self._running = False
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)

    # Modes ------------------------------------------------------------------

    def change_mode(self, mode) -> bool:
        try:
            result = self.client.ChangeMode(mode)
        except Exception as error:  # noqa: BLE001 - report and let the caller decide
            print(f"ChangeMode({mode}) failed: {error}", flush=True)
            return False
        if result not in (None, 0):
            print(f"ChangeMode({mode}) returned {result}", flush=True)
            return False
        return True

    def enter_custom(self) -> bool:
        """Requests CUSTOM mode unless a fault came first (checked under the mode lock)."""
        with self._mode_lock:
            if self.fault is not None:
                return False
            return self.change_mode(self.sdk.RobotMode.kCustom)

    def emergency(self, reason: str) -> bool:
        """Damping mode: motors go soft and the robot sinks or falls. Use a gantry.

        Mode requests are serialized by the mode lock: a CUSTOM request in flight is
        followed by DAMPING, and a fault that wins the lock keeps CUSTOM from being
        sent. During a PREP handover the watchdog is off and the last command keeps
        going out until release() is done; release() falls back to DAMPING itself.

        Returns False, without waiting, when a PREP handover holds the mode lock (the
        publisher then keeps publishing), else True once the fault is handled.
        """
        while not self._mode_lock.acquire(timeout=0.002):
            if self.fault == "stopping":
                return False
        try:
            if self.fault is not None:
                return self.fault != "stopping"
            self.fault = reason
            self.expect_targets = False
            print(f"\n!!! EMERGENCY STOP: {reason}. Switching to damping mode.", flush=True)
            self.change_mode(self.sdk.RobotMode.kDamping)
            self._running = False
        finally:
            self._mode_lock.release()
        self.stop_publishing()
        return True

    def release(self) -> None:
        """Normal stop: hand the robot back to its own PREP (stand) controller."""
        with self._mode_lock:
            if self.fault is not None:
                return
            self.fault = "stopping"
            # The policy has stopped: publish its last targets until PREP is in.
            self.expect_targets = False
            print("Switching to PREP mode ...", flush=True)
            if not self.change_mode(self.sdk.RobotMode.kPrepare):
                print("PREP failed, switching to damping mode", flush=True)
                self.change_mode(self.sdk.RobotMode.kDamping)
            self.fault = "stopped"
            self._running = False
        self.stop_publishing()

    def close(self) -> None:
        self.stop_publishing()
        self.publisher.CloseChannel()
