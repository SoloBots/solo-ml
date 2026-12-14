"""Listens to the K1's sensor data and reports how often and how regularly it arrives.

Run this first, before deploy.py. It never sends a command, so the robot can be in
any mode. The policy runs at 50 Hz and needs a fresh ``low_state`` (joint angles and
speeds, IMU) every step; Booster's own deploy script expects about 500 Hz.

    python3 check_rates.py                      # on the robot, Booster's Python SDK
    python3 check_rates.py --net 192.168.10.102 # from a laptop on the robot's network
    python3 check_rates.py --ros2               # the same topic through rclpy
    python3 check_rates.py --fake-robot         # rehearsal on a PC (fake_sdk.py)

With ``--ros2`` it needs a sourced ROS 2 workspace with ``booster_interface`` built
(github.com/BoosterRobotics/booster_robotics_sdk_ros2). ``ros2 topic hz /low_state``
and ``ros2 topic list`` show the same from the command line.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from k1_sdk import SDK_JOINTS, StateReader


def report(gaps: np.ndarray, seconds: float, label: str) -> None:
    if gaps.size == 0:
        print(f"{label}: no messages in {seconds:.0f} s")
        return
    ms = gaps * 1000.0
    print(
        f"{label}: {1.0 / gaps.mean():.1f} Hz  gap ms p50 {np.percentile(ms, 50):.2f}  "
        f"p99 {np.percentile(ms, 99):.2f}  max {ms.max():.2f}  "
        f"gaps > 20 ms (one policy step): {int((ms > 20.0).sum())}"
    )


def check_sdk(sdk, seconds: float) -> int:
    reader = StateReader(sdk)
    if reader.wait(3.0) is None:
        print("No low_state within 3 s. Wrong --net interface, or the robot's services are not running?")
        return 1
    first = reader.latest()
    start_count = reader.count
    time.sleep(seconds)
    last = reader.latest()
    assert first is not None and last is not None
    print(f"\n{reader.count - start_count} low_state messages in {seconds:.0f} s")
    if reader.wrong_size:
        print(f"{reader.wrong_size} messages had no {len(SDK_JOINTS)} serial motors (not a K1?)")
    report(reader.gaps(seconds), seconds, "low_state")
    print(f"\nIMU rpy {np.round(last.rpy, 3)} rad  gyro {np.round(last.gyro, 3)} rad/s  acc {np.round(last.acc, 2)}")
    print("\njoint                    q (rad)  dq (rad/s)  tau (Nm)  temp  motor Hz  lost (+new)")
    for i, name in enumerate(SDK_JOINTS):
        print(
            f"{name:22s} {last.q[i]:+8.3f} {last.dq[i]:+10.3f} {last.tau[i]:+9.2f} {last.temperature[i]:5d}"
            f" {last.motor_hz[i]:9d}  {last.lost[i]} ({int(last.lost[i]) - int(first.lost[i]):+d})"
        )
    reader.close()
    return 0


def dump_robot_model(sdk, path: str) -> None:
    """Asks the robot for its own model (GetRobotModel RPC, read-only) and saves it."""
    import json

    client = sdk.B1LocoClient()
    client.Init()
    try:
        text = client.GetRobotModel().to_json_str()
    except Exception as error:  # noqa: BLE001 - older firmware may not have it
        print(f"GetRobotModel failed: {error}")
        return
    Path(path).write_text(text)
    model = (json.loads(text) or {}).get("robot_model") or {}
    print(f"\nrobot model saved to {path}. Joints (lower, upper, effort Nm, velocity rad/s):")
    for joint in model.get("joints", []) or []:
        limit = joint.get("limit") or {}
        print(
            f"  {joint.get('name', '?'):24s} {joint.get('type', ''):10s} "
            f"{limit.get('lower', '')} {limit.get('upper', '')} {limit.get('effort', '')} {limit.get('velocity', '')}"
        )


def check_ros2(seconds: float) -> int:
    import rclpy
    from booster_interface.msg import LowState
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data

    rclpy.init()
    node = Node("k1_rate_check")
    arrivals: list[float] = []
    last: list = [None]

    def on_state(msg) -> None:
        arrivals.append(time.monotonic())
        last[0] = msg

    # Booster publishes best effort or reliable depending on the firmware; the
    # sensor-data profile (best effort) receives both.
    node.create_subscription(LowState, "/low_state", on_state, qos_profile_sensor_data)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.01)
    node.destroy_node()
    rclpy.shutdown()
    print(f"\n{len(arrivals)} /low_state messages in {seconds:.0f} s")
    report(np.diff(np.array(arrivals)), seconds, "/low_state (rclpy)")
    if last[0] is not None:
        msg = last[0]
        print(f"serial motors {len(msg.motor_state_serial)}, parallel motors {len(msg.motor_state_parallel)}")
        print(f"IMU rpy {np.round(np.array(msg.imu_state.rpy), 3)}  gyro {np.round(np.array(msg.imu_state.gyro), 3)}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--net", default="127.0.0.1", help="network interface/address for DDS (SDK only)")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--ros2", action="store_true", help="subscribe with rclpy instead of Booster's SDK")
    parser.add_argument("--fake-robot", action="store_true", help="simulated K1 from fake_sdk.py")
    parser.add_argument(
        "--robot-model",
        metavar="FILE",
        help="also save the robot's own model (joints, limits, efforts) from the GetRobotModel RPC to FILE",
    )
    args = parser.parse_args()

    if args.ros2:
        sys.exit(check_ros2(args.seconds))
    if args.fake_robot:
        import fake_sdk as sdk
    else:
        import booster_robotics_sdk_python as sdk
    sdk.ChannelFactory.Instance().Init(0, args.net)
    code = check_sdk(sdk, args.seconds)
    if args.robot_model and not args.fake_robot:
        dump_robot_model(sdk, args.robot_model)
    if args.fake_robot:
        sdk.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
