# Running the walking policy on the real K1

> **Untested on hardware.** Everything here has only run against `fake_sdk.py`, a
> MuJoCo K1 behind the same API. Go through the steps below in order, with the
> robot on a gantry or held, and stop at the first surprise.

| File | |
| --- | --- |
| `check_rates.py` | Listens to the sensor data and reports rate, jitter, packet loss, IMU and joints. Never sends anything. |
| `deploy.py` | Runs `policy.onnx` on the robot: sensors in, joint targets out, with safety stops. |
| `k1_sdk.py` | Sensor reading and joint commands with Booster's Python SDK. |
| `fake_sdk.py` | MuJoCo stand-in for the SDK, for rehearsals on a PC (`--fake-robot`). |
| `../policy_runtime.py` | Observations, actions and gait clock. `play.py` uses the same code, so sim and robot feed the policy identically. |

## How the robot is reached

Booster's SDK (`pip install booster_robotics_sdk_python`) talks DDS directly. Its
topics are the robot's ROS 2 topics, so no ROS node is needed in between:

| SDK topic | ROS 2 | Type | |
| --- | --- | --- | --- |
| `rt/low_state` | `/low_state` | `booster_interface/msg/LowState` | joints (`motor_state_serial`: q, dq, tau_est, temperature, lost), IMU (`rpy`, `gyro`, `acc`) |
| `rt/joint_ctrl` | `/joint_ctrl` | `booster_interface/msg/LowCmd` | per joint q, dq, tau, kp, kd; `cmd_type` SERIAL = ankle pitch/roll as joints |

Modes are switched with `B1LocoClient.ChangeMode`: DAMPING (motors soft), PREP
(Booster's own stand), CUSTOM (our `joint_ctrl` drives the motors). Everybody who
runs their own controller on the K1 uses this channel:

* B-Human's code release: no ROS, but Booster's C++ SDK. `Src/Apps/Booster/Main.cpp`
  and `Src/Modules/Infrastructure/BoosterProvider` subscribe to `rt/low_state`,
  publish `LowCmd` (SERIAL) on `rt/joint_ctrl` once per `low_state`, and switch
  CUSTOM/DAMPING.
* Booster's RL deploy script
  ([booster_gym/deploy](https://github.com/BoosterRobotics/booster_gym/tree/main/deploy)).
* BoosterOS (`pip install boosteros`, the documented SDK at docs.booster.tech) is a
  higher-level layer on top of `booster_robotics_sdk_python`: its `set_joints`
  builds the same SERIAL `LowCmd` and writes it to the same publisher.

The ROS 2 message definitions are in
[booster_robotics_sdk_ros2](https://github.com/BoosterRobotics/booster_robotics_sdk_ros2).

### Serial or parallel ankles?

The real K1 ankle is a parallel linkage: two motors per ankle (the SDK calls them
"crank up/down"). The firmware converts: `low_state` carries both
`motor_state_parallel` (the motors) and `motor_state_serial` (virtual ankle pitch
and roll joints), and a SERIAL `LowCmd` commands the virtual joints. B-Human,
Booster and this task all train on a serial-ankle model and command SERIAL, so
the serial model is the right one; the parallel model only matters for simulating
the linkage itself. `check_rates.py --robot-model model.json` saves the robot's own
model (joint names, limits, efforts) from the `GetRobotModel` RPC for comparison.

## Setup on the robot

Run on the robot's own computer if possible (DDS over the robot's Ethernet adds
latency). Copy `policy_runtime.py`, this `robot/` folder and the `policy.onnx`
(same layout: `policy_runtime.py` next to `robot/`), then:

```sh
pip install -r robot/requirements.txt   # SDK, numpy, onnxruntime (aarch64 wheels exist)
```

## Step 1: check the sensor data

```sh
python3 robot/check_rates.py --robot-model model.json  # on the robot
python3 robot/check_rates.py --net <iface/ip> # from a laptop on the robot's network
python3 robot/check_rates.py --ros2           # the same through rclpy (booster_interface built)
ros2 topic hz /low_state                      # or plain ROS 2
```

What to look for:

* `low_state` rate: the policy runs at 50 Hz and Booster's deploy expects
  around 500 Hz. `deploy.py` refuses to start below 100 Hz (`--min-state-hz`).
* No gaps over 20 ms, `lost` not counting up, every motor reporting its rate.
* IMU: about 0/0 roll/pitch when upright. Lean the robot forward by hand: pitch
  should go **positive** and gyro y positive while it moves (that is the
  convention of the training model; `--fake-robot` shows the same).
* Joint angles in radians near the pose the robot is in (PREP pose: hip pitch
  about -0.2, knee about 0.4).

## Step 2: dry run (sends nothing)

Robot standing in PREP mode (remote), held or on a gantry:

```sh
python3 robot/deploy.py policy.onnx --dry-run --log dry.npz
```

The policy runs on the live sensors and prints its targets. Standing (command
`0 0 0`), `max |target-q|` should stay small (a few hundredths of a radian up to
about 0.1). Large values mean something does not match the training: joint
order, signs, IMU frame or zero offsets. Compare `dry.npz` with a `--fake-robot`
dry run.

## Step 3: on the gantry, then on the ground

```sh
python3 robot/deploy.py policy.onnx --log run1.npz
```

1. Robot in PREP mode, hanging in the gantry with the feet just above the ground.
2. Enter: CUSTOM mode. It first holds the current pose, then moves every joint to
   the policy's default pose in 2 s, with the training PD gains.
3. Enter: the policy starts, standing. Lower the gantry until the feet carry it.
4. Type `0.1 0 0` and Enter to walk slowly, `0` to stand, `q` to stop.

Commands are clipped to ±0.3 m/s forward, ±0.2 m/s sideways, ±0.5 rad/s turning
(`--max-vx/--max-vy/--max-wz`) and ramped at 0.5 m/s² and 1 rad/s²; training
covered -1…2 m/s, ±1 m/s and ±1.5 rad/s.

## Safety stops

| Trigger | Result |
| --- | --- |
| `q`, Ctrl+C, SIGTERM | PREP mode (Booster's stand controller takes over) |
| Roll or pitch over 0.8 rad (`--max-tilt`) | DAMPING mode |
| No `low_state` for 100 ms (checked at the publish rate) | DAMPING mode |
| Policy loop stalls for 100 ms | DAMPING mode |
| Any exception | DAMPING mode |

DAMPING makes the motors soft: the robot sinks or falls. That is why the first
runs need a gantry or a person holding it. Keep the remote at hand too: the
robot's own mode buttons work independently of this script.

## What matches training, and what is a guess

Matched (read from `policy.onnx` metadata or shared code):

* PD gains per joint (`robot_joint_stiffness`/`robot_joint_damping`), default pose, action
  scale and limits, observation layout, history and scales, 50 Hz policy step,
  gait clock: the same code as `play.py`.
* Leg targets are clipped to the model's joint limits (copied into
  `policy_runtime.py`; `play.py` warns if they ever differ from the model).

Open questions that only the robot can answer:

* **Ankles.** Default `--ankle pd` sends position targets with the robot gains,
  as B-Human's K1 code does in its normal position mode. `--ankle torque` does what
  Booster's booster_gym deploy does: the ankle PD runs here in joint space and goes
  out as torque (kp = 0), which the robot maps through the transposed Jacobian
  `--ankle-torque-limit` (30 Nm, Booster's ankle motor peak) clips only that
  proportional torque of each serial ankle joint. The damping still comes on top,
  and the robot maps the serial torques to its two ankle motors afterwards
  (`k1_sdk.py`), so it is no guarantee for either motor's torque.
* **Torques.** Training uses Booster's peak torques with speed-dependent curves
  and a 30 Nm hip pitch (`k1_walk/motors.py`). Policies trained before that could
  rely on torques the robot cannot give: do not take them to the robot. Booster's
  firmware caps the motor current, so a policy asking for more simply gets less
  (the joint stalls and the robot may fall). `tau_est` in low_state is the torque
  before that cap and can read far above it (B-Human saw -75 Nm at a hip pitch).
* **Ankle gains.** The simulated ankles are scaled for the parallel linkage
  (pitch ×1.4, roll ×0.4), so a new policy's `joint_damping` says 2.8/0.8 for
  the ankles. That difference is intended: deploy.py sends the unscaled robot
  gains from `robot_joint_*` (ankles kp 50, kd 2), as B-Human does, and prints
  them at start. Any other difference to training is a mismatch.
* **IMU frame.** Projected gravity comes from the IMU's roll/pitch (Z-Y-X, as in
  booster_gym) and the gyro is used as is: both assume the IMU frame is the
  trunk frame. Check with the lean test in step 1.
* **Joint zero offsets and signs** are assumed to match the model, as the SDK
  examples suggest. The dry run shows it.
* **Latency.** Training randomized 2–8 physics steps (10–40 ms) of actuator delay,
  which should cover DDS plus the loop. Booster's script also low-pass filters the
  targets at 500 Hz; this one does not, because training had no such filter.
* Publish rate: 500 Hz from a separate thread (needed for the ankle torques).

## Rehearsal on a PC

In this task's environment (`uv sync` done):

```sh
uv run python robot/check_rates.py --fake-robot
K1_FAKE_GANTRY=1 uv run python robot/deploy.py policy.onnx --fake-robot   # base pinned
uv run python robot/deploy.py policy.onnx --fake-robot                    # base free
```

`fake_sdk.py` steps the training K1 in MuJoCo in real time (200 Hz `low_state`) and
applies each `joint_ctrl` PD law. It is no model of Booster's firmware: its ankles
are serial joints and PREP just pins the robot in the air.
