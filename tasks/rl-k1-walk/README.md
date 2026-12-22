# rl-k1-walk

A walking policy for the Booster K1 that follows velocity commands (forward,
sideways, turn). Plain PPO with reward shaping only: no motion data, no AMP, no
imitation. Trains with [mjlab](https://github.com/mujocolab/mjlab) on MuJoCo 4 /
MuJoCo Warp and runs in plain MuJoCo 4 afterwards.

## Train on the cluster

```sh
solo ml run rl-k1-walk            # 4096 envs, 10 000 PPO iterations, 24 h limit
solo ml logs rl-k1-walk -f
```

Metrics go to MLflow (experiment `rl-k1-walk`). Checkpoints are saved every 250
iterations to `logs/<run id>/` and to MLflow under `checkpoints/`; each save also
writes an ONNX export. At the end `logs/<run id>/policy.onnx` is the final policy,
logged to MLflow under `policy/`. `Metrics/falls_per_s_standing` and
`Metrics/falls_per_s_walking` show how often robots fall while told to stand or
to walk. A requeued job resumes from its newest
checkpoint (`--no-resume` turns that off).

Each checkpoint is also a model in MLflow, `<run name>_<iteration>`. Find out which one follows
commands best with [`solo ml run rl-k1-walk-test`](../rl-k1-walk-test/README.md).

Other options: `--iterations`, `--num-envs`, `--save-interval`, `--seed`, and the ones
in the next section.

### First flat, then rough ground

One run trains in two stages (`k1_walk/terrain.py`):

1. **Flat**, for the first 5 000 iterations (`--flat-iterations`).
2. **Rough**, for the rest, on the two terrains B-Human trains on: random heights within
   ±5 cm every 20 cm, and 1–2 m plates up to 2 cm higher or lower. Each comes in levels
   from 0 (flat) to 10 (B-Human's full roughness). Robots start on levels 0–2. A robot
   moves up a level when it gets through an episode without falling and covers at least
   70 % of the distance it was told to walk. It moves down when it falls or covers less
   than 50 %. After level 10 it continues on a random level, so flat ground stays in the mix.

`Curriculum/terrain/rough_stage` in MLflow turns from 0 to 1 at the switch, and
`Curriculum/terrain/level` (also per terrain: `level_random`, `level_discrete`) shows how far
the robots have climbed. Because of the random levels after 10, a policy that copes with
everything averages clearly below 10.

```sh
python train.py --init-from model_9999.pt --iterations 5000   # rough stage only, from a flat policy
python train.py --mjlab-task Solo-K1-Walk-Flat                # flat ground only, as before
```

`--init-from` takes a checkpoint of an earlier run. The iterations it was trained for count
towards `--flat-iterations`, so a finished flat policy goes straight to rough ground. A
requeued job stays in its stage, but its robots climb again from levels 0–2.

## Watch it walk

Get the policy, either from MLflow (`policy/policy.onnx` of the run) or with
`solo ml pull rl-k1-walk`, then in this folder:

```sh
uv run python play.py path/to/policy.onnx                 # MuJoCo viewer
uv run python play.py policy.onnx --cmd 0.5 0 0           # start at 0.5 m/s forward
uv run python play.py policy.onnx --headless --cmd 0.5 0 0 --seconds 10
uv run python play.py policy.onnx --mjlab-task Solo-K1-Walk-Rough   # on level 10 rough ground
```

In the viewer, Up/Down change the forward speed, `,`/`.` the sideways speed,
Left/Right the turn rate (steps of 0.1), Home stands still (all zero). You can also type `vx vy wz`
in the terminal. On macOS start it with `uv run mjpython play.py ...`.

`play.py` does not use mjlab's simulator: it builds the same K1 scene, then steps
it with plain CPU MuJoCo and runs the policy with ONNX Runtime, the way the robot
would. Joint order, default pose, PD gains, action scale and the observation
layout come from the metadata in `policy.onnx`. It is a sim-to-sim check and the
reference for running the policy in solo-core.

`play_many.py` is a load test: six K1s (`--robots N`) in one scene, each with a
new random command every few seconds. Every two seconds it prints the real-time
factor, how fast physics plus policy alone could run (`max`), and the milliseconds
per policy step for physics, the policy and the viewer. `max` below 1 means the CPU
is too slow; a good `max` with low fps points at the graphics. `--ort-threads 1`
limits ONNX Runtime to one thread, `--headless --seconds 20` skips drawing.

```sh
uv run python play_many.py path/to/policy.onnx
```

Note: for the viewer make sure the GPU is used. In wsl you can set this in the .bashrc:
```bash
echo 'export GALLIUM_DRIVER=d3d12' >> ~/.bashrc && source ~/.bashrc
```

### What the policy sees and does (50 Hz)

The setup follows B-Human's K1 walk (see below).

| Input | Size | |
| --- | --- | --- |
| `projected_gravity` | 3 × 10 | gravity direction in the trunk frame, last 10 steps |
| `base_ang_vel` | 3 × 10 | IMU gyro, rad/s, last 10 steps |
| `joint_pos` | 12 × 10 | leg joint angles minus the default pose, last 10 steps |
| `actions` | 13 × 10 | the previous outputs (clipped), last 10 steps |
| `command` | 3 | vx, vy (m/s), wz (rad/s) |
| `gait` | 2 | gait clock: cos and sin of the phase, (0, 0) while standing |
| `joint_vel` | 12 | leg joint speeds × 0.1 |

Output, 13 numbers:

* 12 leg joint targets in radians, `default + clip(action, ±2)`, within the joint
  limits, tracked by the motors' PD controllers.
* Step frequency: 1.5 Hz + `clip(action, ±0.5)`. An all-zero command means
  "stand": the frequency is 0 and the clock stops. Any other command walks.

Arms and head hold their default pose.

### Policy interface version

`policy.onnx` carries `policy_interface` (now `k1-walk/1`) in its metadata, set from
`POLICY_INTERFACE` in `policy_runtime.py`. play.py, deploy.py and the simulator refuse a
policy whose version they don't speak, or whose observation terms or action count they
can't handle, instead of walking badly. Policies from before the key are checked by
their terms and actions only. Bump the number whenever the observations or actions
change in a way `policy_runtime.py` has to follow.

The 3D simulator (solo-core `tools/sim3d`) runs the policy on the robot model that
training simulates. `export_robot.py OUT_DIR` writes it without mjlab: `k1.xml`
(actuators, gains, sensors, start pose; only the meshes that collide), `meshes/` and
`robot.toml` (MuJoCo options, decimation, torque-speed curves). Commit them in
solo-core's `models/rl-k1-walk/robot/` whenever the robot, motors or physics change.

To use a policy in the simulator or on the robot, pin it in solo-core with
`solo ml promote <run>`: it copies `policy.onnx` to `solo-core/models/rl-k1-walk/`
together with a `provenance.toml` (run, job, solo-ml commit, sha256).

## Run it on the real K1

`robot/` has a sensor rate check and a deploy script for the physical robot through
Booster's Python SDK, sharing `policy_runtime.py` with `play.py`. It is untested on
hardware so far: read [robot/README.md](robot/README.md) first.

## Where it comes from

* **Robot model, scene and domain randomization**: Team Whirlwind's
  [booster_mjlab](https://github.com/IntelligentRoboticsLab/booster_mjlab)
  (Apache-2.0), used as a pinned dependency, not copied. Its K1 model has
  real-robot joint limits, motor armature, actuator delay and domain
  randomization (friction, PD gains, masses, encoder bias, pushes).
* **Motors** (`k1_walk/motors.py`), on advice from B-Human's K1 developer:
  * Booster's published peak torques (hip roll 57, hip yaw 30, knee 96, ankle
    motors 30, arms 14, head 6 Nm), with the hip pitch held at 30 Nm (Booster: 40)
    because higher torques put B-Human's hip pitch motors into a protect mode;
  * above standstill the torque falls with speed along his torque-speed curves,
    fitted to the motor maker's (Encos) curves and clipped to Booster's limits;
    head gains 10/1 as in his setup;
  * the parallel-ankle trick from Booster's booster_train: in simulation every
    ankle pitch value (torque, speed, armature, damping) is ×1.4 and every ankle
    roll value ×0.4, stiffness unchanged. The real robot gets the unscaled gains
    (kp 50, kd 2), which training writes into `policy.onnx` as
    `robot_joint_stiffness`/`robot_joint_damping` for `robot/deploy.py`.
    `play.py` keeps the scaled ankles, like training.
  * The `torque_limits`/`torque_tiredness` rewards still measure against
    B-Human's URDF efforts 30/35/20/40/20 Nm.
* **Everything the policy sees, does and is rewarded for**: B-Human's K1 walk in
  [IsaacGymRL](https://github.com/bhuman/MachineLearning/tree/master/IsaacGymRL)
  (`envs/t1.py`, `envs/K1.yaml`, Apache-2.0):
  * default leg pose, legs-only actions with a learned step frequency, gait
    clock (`k1_walk/gait.py`);
  * observation history and sensor noise (`k1_walk/env_cfg.py`);
  * command sampling: x −1…2 m/s, y ±1 m/s, turn ±1.5 rad/s, new command every
    8–12 s, 10 % standing, 10 % slow (`k1_walk/commands.py`);
  * all 30 reward terms with their weights (`k1_walk/rewards.py`);
  * episodes end 0.1 s after the trunk drops below 0.2 m; other contacts with the
    ground are penalized, not fatal (`k1_walk/state.py`);
  * the two rough terrains and their heights (`k1_walk/terrain.py`);
  * PPO: discount 0.98, 20 passes over each batch, starting action noise
    0.135 rad, their network sizes (`k1_walk/rl_cfg.py`);
* **Differences from B-Human**, where their IsaacGym setup has no direct
  counterpart:
  * Foot contact comes from MuJoCo's contact sensor, not their sole-corner
    height check. The ground height for `base_height` is the lower sole, not the
    terrain height under the trunk.
  * B-Human trains on the full roughness from the start, without a flat stage or levels,
    and gives every 5 m of ground its own friction. Here friction varies per robot.
  * Pushes and the other randomization are booster_mjlab's, not B-Human's kicks.
    The extra sensor noise B-Human adds to the history of standing robots is not
    ported.
  * PPO is RSL-RL's: left/right mirroring by data augmentation instead of their
    symmetry loss, and the action noise clamped to 0.1–0.2 rad instead of their
    entropy target.
* `booster_mjlab` pins an older mjlab on MuJoCo 3.11; `pyproject.toml` overrides
  it with mjlab's main branch (MuJoCo 4.0), which runs its K1 tasks unchanged.

Policies trained before this layout (22 actions) do not run with this `play.py`.
Use the `play.py` from the commit they were trained on.
