"""Runs a trained rl-k1-walk policy on the real Booster K1. UNTESTED ON HARDWARE.

Observations and actions come from ../policy_runtime.py, the same code play.py
uses in MuJoCo. Sensor data and joint commands go through Booster's Python SDK
(k1_sdk.py). Read robot/README.md before the first run, and run check_rates.py and a
``--dry-run`` first.

    python3 deploy.py policy.onnx --dry-run     # sensors + policy, sends nothing
    python3 deploy.py policy.onnx               # takes control of the robot
    python3 deploy.py policy.onnx --fake-robot  # rehearsal against MuJoCo (fake_sdk.py)

Sequence: the robot stands in PREP mode (remote control), held or on a gantry. Enter
switches to CUSTOM mode, holding the current pose with the training PD gains, then
moves all joints to the policy's default pose in 2 s. A second Enter starts the
policy, standing (command 0 0 0). Then type ``vx vy wz`` and Enter to walk, ``0`` to
stand, ``q`` to stop.

Stops:

* ``q``, Ctrl+C or SIGTERM: back to PREP mode (Booster's own standing controller).
* Trunk tilted more than --max-tilt, no ``low_state`` for 100 ms, the policy loop
  stalling for 100 ms, or any error: DAMPING mode. The motors go soft and the robot
  sinks to the ground, so keep it on a gantry or have someone hold it.
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from k1_sdk import SDK_JOINTS, Commander, StateReader

from policy_runtime import STEP_DT, Policy, Sensors, Walker, projected_gravity_from_rpy

ANKLE_TORQUE_LIMIT = 30.0  # Booster's peak torque for the ankle motors (E4310)


class Command:
    """Velocity command from the terminal, clipped to the limits and ramped."""

    def __init__(self, limits: np.ndarray, accel: np.ndarray) -> None:
        self.limits, self.accel = limits, accel
        self.target = np.zeros(3)
        self.value = np.zeros(3)
        self.quit = threading.Event()
        self._lock = threading.Lock()

    def read_stdin(self) -> None:
        for line in sys.stdin:
            text = line.strip().lower()
            if text in ("q", "quit", "exit"):
                self.quit.set()
                return
            if text in ("0", "s", "stop", "stand"):
                values = [0.0, 0.0, 0.0]
            else:
                try:
                    values = [float(v) for v in text.split()]
                except ValueError:
                    values = []
            if len(values) != 3:
                print("type: vx vy wz  (m/s, m/s, rad/s), 0 to stand, q to stop", flush=True)
                continue
            if not np.all(np.isfinite(values)):
                print("commands must be finite numbers", flush=True)
                continue
            target = np.round(np.clip(values, -self.limits, self.limits), 3) + 0.0
            with self._lock:
                self.target = target
            print(f"command -> vx {target[0]:+.2f}  vy {target[1]:+.2f}  wz {target[2]:+.2f}", flush=True)
        # stdin closed (e.g. started without a terminal): keep the last command.

    def step(self, dt: float) -> np.ndarray:
        """Moves the command toward the typed one, at most accel * dt per step."""
        with self._lock:
            target = self.target
        self.value = self.value + np.clip(target - self.value, -self.accel * dt, self.accel * dt)
        return self.value.copy()


class Deployment:
    def __init__(self, args, sdk) -> None:
        self.args, self.sdk = args, sdk
        self.policy = Policy(args.policy)
        p = self.policy
        if set(p.joint_names) != set(SDK_JOINTS):
            sys.exit(f"policy joints {p.joint_names} do not match the K1's {SDK_JOINTS}")
        if p.robot_joint_stiffness is None or p.robot_joint_damping is None:
            sys.exit("policy.onnx has no joint_stiffness/joint_damping metadata: the PD gains must match training")
        order = {name: i for i, name in enumerate(p.joint_names)}
        to_sdk = np.array([order[name] for name in SDK_JOINTS])
        # The robot's gains: the ankles get the unscaled damping (k1_walk/motors.py).
        self.kp = p.robot_joint_stiffness[to_sdk]
        self.kd = p.robot_joint_damping[to_sdk]
        self.default_pose = p.default_joint_pos[to_sdk]
        sdk_index = {name: i for i, name in enumerate(SDK_JOINTS)}
        self.legs = np.array([sdk_index[name] for name in p.leg_names])
        self.walker = Walker(p)
        print("PD gains for the robot, in SDK order:")
        for name, kp, kd, q0 in zip(SDK_JOINTS, self.kp, self.kd, self.default_pose):
            print(f"  {name:22s} kp {kp:6.1f}  kd {kd:5.2f}  default {q0:+.3f}")

        self.reader = StateReader(sdk)
        self.commander: Commander | None = None
        limits = np.array([args.max_vx, args.max_vy, args.max_wz])
        self.command = Command(limits, np.array([args.accel_lin, args.accel_lin, args.accel_ang]))
        self.log: dict[str, list] = {
            k: [] for k in ("time", "obs", "action", "targets", "q", "dq", "rpy", "gyro", "command", "loop_ms")
        }

    # Sensors ---------------------------------------------------------------

    def sensors(self, state) -> Sensors:
        return Sensors(
            gyro=state.gyro,
            projected_gravity=projected_gravity_from_rpy(*state.rpy),
            leg_pos=state.q[self.legs],
            leg_vel=state.dq[self.legs],
        )

    def check_sensors(self) -> None:
        state = self.reader.wait(3.0)
        if state is None:
            sys.exit("No low_state within 3 s. Check --net and that the robot's services run.")
        count, start = self.reader.count, time.monotonic()
        time.sleep(1.0)
        rate = (self.reader.count - count) / (time.monotonic() - start)  # includes any silence
        gaps = self.reader.gaps(1.0)
        age = self.reader.age()
        print(f"low_state: {rate:.0f} Hz, worst gap {gaps.max() * 1000 if gaps.size else float('inf'):.1f} ms")
        if rate < self.args.min_state_hz or age > 0.05:
            sys.exit(
                f"low_state comes at {rate:.0f} Hz (newest {age * 1000:.0f} ms old), "
                f"need --min-state-hz {self.args.min_state_hz} and data younger than 50 ms"
            )
        state = self.reader.latest()
        tilt = np.abs(state.rpy[:2]).max()
        print(f"trunk roll {state.rpy[0]:+.3f} pitch {state.rpy[1]:+.3f} rad")
        if tilt > 0.3 and not self.args.dry_run:
            sys.exit("the trunk is tilted more than 0.3 rad: stand the robot up in PREP mode first")

    # Control ---------------------------------------------------------------

    def take_control(self) -> None:
        sdk, args = self.sdk, self.args
        self.commander = Commander(
            sdk,
            self.reader,
            self.kp,
            self.kd,
            ankle_torque=args.ankle == "torque",
            ankle_torque_limit=args.ankle_torque_limit,
            publish_hz=args.publish_hz,
            max_tilt=args.max_tilt,
        )
        input("\nRobot in PREP mode, on a gantry or held? Enter takes control (CUSTOM mode), Ctrl+C aborts ...")
        start = self.reader.latest().q.copy()
        self.commander.set_targets(start)  # hold the current pose first: no jump
        self.commander.publish_once()
        self.commander.start()
        if not self.commander.enter_custom():
            raise RuntimeError(self.commander.fault or "could not switch to CUSTOM mode")
        print(f"CUSTOM mode. Moving to the default pose in {args.ramp_seconds:.1f} s ...", flush=True)
        steps = max(1, int(args.ramp_seconds / STEP_DT))
        for i in range(1, steps + 1):
            self.guard()
            alpha = i / steps
            self.commander.set_targets((1 - alpha) * start + alpha * self.default_pose)
            time.sleep(STEP_DT)

    def guard(self) -> None:
        """Raises when it is no longer safe to go on."""
        if self.commander is not None and self.commander.fault is not None:
            raise RuntimeError(self.commander.fault)
        state = self.reader.latest()
        tilt = float(np.abs(state.rpy[:2]).max())
        if tilt > self.args.max_tilt and not self.args.dry_run:
            raise RuntimeError(f"trunk tilted {tilt:.2f} rad (> --max-tilt {self.args.max_tilt})")

    def run_policy(self) -> None:
        args = self.args
        targets = self.default_pose.copy()
        if self.commander is not None:
            input("Default pose reached. Enter starts the policy (standing) ...")
            self.guard()
            self.commander.set_targets(targets)  # fresh stamp for the watchdog
            self.commander.expect_targets = True
        print("Policy running. Type 'vx vy wz' and Enter to walk, 0 to stand, q to stop.", flush=True)
        threading.Thread(target=self.command.read_stdin, daemon=True).start()
        self.walker.reset()
        start = time.monotonic()
        next_time = start
        last_print = start
        overruns = 0
        loop_ms: list[float] = []
        while not self.command.quit.is_set():
            now = time.monotonic()
            if now < next_time:
                time.sleep(min(next_time - now, 0.0005))
                continue
            if now - next_time > 0.5 * STEP_DT:
                overruns += 1
            next_time += STEP_DT
            if now - next_time > STEP_DT:  # far behind: skip, do not run a burst of steps
                next_time = now + STEP_DT
            self.guard()
            state = self.reader.latest()
            command = self.command.step(STEP_DT)
            legs = self.walker.step(self.sensors(state), command)
            targets[self.legs] = legs
            if self.commander is not None:
                self.commander.set_targets(targets)
            took = (time.monotonic() - now) * 1000.0
            loop_ms.append(took)
            self.record(now - start, state, command, targets, took)
            if now - last_print >= args.print_every:
                self.print_status(now - start, state, command, targets, loop_ms, overruns)
                loop_ms.clear()
                last_print = now
            if args.seconds and now - start >= args.seconds:
                break

    def print_status(self, t, state, command, targets, loop_ms, overruns) -> None:
        legs = self.legs
        error = np.abs(targets[legs] - state.q[legs]).max()
        commander = self.commander
        extra = f"  sent {commander.sent} late {commander.late}" if commander else "  (dry run: nothing sent)"
        print(
            f"{t:6.1f} s  cmd {np.round(command, 2)}  phase {self.walker.phase:.2f} f {self.walker.frequency:.2f} Hz  "
            f"rpy {np.round(state.rpy[:2], 3)}  max |target-q| {error:.3f} rad  "
            f"step {np.mean(loop_ms):.1f}/{np.max(loop_ms):.1f} ms  overruns {overruns}  "
            f"state age {self.reader.age() * 1000:.1f} ms{extra}",
            flush=True,
        )

    def record(self, t, state, command, targets, took) -> None:
        if not self.args.log:
            return
        log = self.log
        log["time"].append(t)
        log["obs"].append(self.walker.last_obs)
        log["action"].append(self.walker.last_raw_action)
        log["targets"].append(targets.copy())
        log["q"].append(state.q)
        log["dq"].append(state.dq)
        log["rpy"].append(state.rpy)
        log["gyro"].append(state.gyro)
        log["command"].append(command)
        log["loop_ms"].append(took)

    def save_log(self) -> None:
        if not self.args.log or not self.log["time"]:
            return
        np.savez_compressed(
            self.args.log, joint_names=np.array(SDK_JOINTS), **{k: np.array(v) for k, v in self.log.items()}
        )
        print(f"log: {self.args.log} ({len(self.log['time'])} steps)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", help="policy.onnx from a training run")
    parser.add_argument("--net", default="127.0.0.1", help="network interface/address for DDS")
    parser.add_argument("--dry-run", action="store_true", help="read sensors and run the policy, send nothing")
    parser.add_argument("--fake-robot", action="store_true", help="simulated K1 from fake_sdk.py instead of the SDK")
    parser.add_argument("--max-vx", type=float, default=0.3, help="m/s (training: -1..2)")
    parser.add_argument("--max-vy", type=float, default=0.2, help="m/s (training: +-1)")
    parser.add_argument("--max-wz", type=float, default=0.5, help="rad/s (training: +-1.5)")
    parser.add_argument("--accel-lin", type=float, default=0.5, help="command ramp, m/s per s")
    parser.add_argument("--accel-ang", type=float, default=1.0, help="command ramp, rad/s per s")
    parser.add_argument("--max-tilt", type=float, default=0.8, help="roll/pitch (rad) that triggers damping")
    parser.add_argument("--min-state-hz", type=float, default=100.0)
    parser.add_argument("--publish-hz", type=float, default=500.0, help="joint_ctrl rate")
    parser.add_argument(
        "--ankle",
        choices=("torque", "pd"),
        default="pd",
        help="pd: position targets like the other joints (B-Human's K1 code); "
        "torque: ankle PD here, sent as torque (Booster's booster_gym deploy)",
    )
    parser.add_argument("--ankle-torque-limit", type=float, default=ANKLE_TORQUE_LIMIT, help="Nm")
    parser.add_argument("--ramp-seconds", type=float, default=2.0)
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0: until q)")
    parser.add_argument("--print-every", type=float, default=1.0)
    parser.add_argument("--log", default="", help="save observations, actions and sensors to this .npz")
    args = parser.parse_args()

    if args.fake_robot:
        import fake_sdk as sdk
    else:
        import booster_robotics_sdk_python as sdk

    sdk.ChannelFactory.Instance().Init(0, args.net)
    deployment = Deployment(args, sdk)

    def on_sigterm(*_) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_sigterm)
    code = 0
    try:
        deployment.check_sensors()
        if not args.dry_run:
            deployment.take_control()
        deployment.run_policy()
        if deployment.commander is not None:
            deployment.commander.release()
    except KeyboardInterrupt:
        print("\nCtrl+C")
        if deployment.commander is not None:
            deployment.commander.release()
    except Exception as error:  # noqa: BLE001 - any error means: stop the robot
        code = 1
        if deployment.commander is not None:
            deployment.commander.emergency(f"{type(error).__name__}: {error}")
        else:
            print(f"error: {error}")
    finally:
        if deployment.commander is not None:
            deployment.commander.close()
        deployment.reader.close()
        deployment.save_log()
        if args.fake_robot:
            sdk.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
