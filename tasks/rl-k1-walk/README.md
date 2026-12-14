# rl-k1-walk

A walking policy for the Booster K1 that follows velocity commands (forward,
sideways, turn). Plain PPO with reward shaping only: no motion data, no AMP, no
imitation. Trains with [mjlab](https://github.com/mujocolab/mjlab) on MuJoCo 4 /
MuJoCo Warp and runs in plain MuJoCo 4 afterwards.

## Train on the cluster

```sh
solo ml run rl-k1-walk            # 4096 envs, 10 000 PPO iterations, 12 h limit
solo ml logs rl-k1-walk -f
```

Metrics go to MLflow (experiment `rl-k1-walk`). Checkpoints are saved every 250
iterations to `logs/<run id>/` and to MLflow under `checkpoints/`; each save also
writes an ONNX export. At the end `logs/<run id>/policy.onnx` is the final policy,
logged to MLflow under `policy/`. `Metrics/falls_per_s_standing` and
`Metrics/falls_per_s_walking` show how often robots fall while told to stand or
to walk. A requeued job resumes from its newest
checkpoint (`--no-resume` turns that off).

Other options: `--mjlab-task Solo-K1-Walk-Rough` (up to 10 cm of bumps and
slopes), `--iterations`, `--num-envs`, `--save-interval`, `--seed`.

## Watch it walk

Get the policy, either from MLflow (`policy/policy.onnx` of the run) or with
`solo ml pull rl-k1-walk`, then in this folder:

```sh
uv run python play.py path/to/policy.onnx                 # MuJoCo viewer
uv run python play.py policy.onnx --cmd 0.5 0 0           # start at 0.5 m/s forward
uv run python play.py policy.onnx --headless --cmd 0.5 0 0 --seconds 10
```

In the viewer, Up/Down change the forward speed, `,`/`.` the sideways speed,
Left/Right the turn rate (steps of 0.1), Home stops. You can also type `vx vy wz`
in the terminal. On macOS start it with `uv run mjpython play.py ...`.

`play.py` does not use mjlab's simulator: it builds the same K1 scene, then steps
it with plain CPU MuJoCo and runs the policy with ONNX Runtime, the way the robot
would. Joint order, default pose, PD gains, action scale and the observation
layout come from the metadata in `policy.onnx`. It is a sim-to-sim check and the
reference for running the policy in solo-core.

Note: for the viewer make sure the GPU is used. In wsl you can set this in the .bashrc:
```bash
echo 'export GALLIUM_DRIVER=d3d12' >> ~/.bashrc && source ~/.bashrc
```

### What the policy sees and does (50 Hz)

| Input | Size | |
| --- | --- | --- |
| `base_ang_vel` | 3 | IMU gyro, rad/s |
| `projected_gravity` | 3 | gravity direction in the trunk frame |
| `joint_pos` | 22 | joint angle minus the default pose |
| `joint_vel` | 22 | joint velocity |
| `actions` | 22 | the previous output |
| `command` | 3 | vx, vy (m/s), wz (rad/s) |
| `gait` | 2 | gait clock: cos and sin of the phase, (0, 0) while standing |

Output: 22 joint position targets, `default + action_scale * action`, tracked by
the motors' PD controllers (gains in the metadata).

## Where it comes from

* **Robot model, environment and PPO settings**: Team Whirlwind's
  [booster_mjlab](https://github.com/IntelligentRoboticsLab/booster_mjlab)
  (Apache-2.0), used as a pinned dependency, not copied. We use its plain-PPO
  K1 velocity task (`Mjlab-Velocity-Flat-DA-Booster-K1`, the one without AMP)
  with left/right mirror augmentation. Its K1 model has real-robot joint limits,
  motor armature and torque limits, actuator delay and domain randomization
  (friction, PD gains, masses, encoder bias, pushes).
* **From B-Human's** [IsaacGymRL](https://github.com/bhuman/MachineLearning/tree/master/IsaacGymRL)
  (Apache-2.0): a gait clock (1.5 Hz) with a reward for lifting the left foot
  around phase 0.25 and the right one around 0.75 while the other stands (their
  `feet_swing`), so the feet take turns instead of shuffling or hopping together
  (`k1_walk/gait.py`). A trunk-height penalty (their `base_height`) so it
  stands upright instead of crouching, a cost for falling worth several seconds of reward (their `terminate`),
  gentler starts (±0.3 m/s like theirs),
  and 10 % slow commands within ±0.2 m/s
  (their `slow_proportion`) so it learns to walk slowly (`k1_walk/commands.py`).
  Also a penalty for a stance narrower than 15 cm (their
  `feet_distance`; the K1 stands with 19 cm between the feet), so the legs never
  cross. Worth trying next from their walk: letting the policy adjust the step
  frequency (their 13th action), legs-only control with fixed arms,
  observation history, foot yaw and roll terms.
* `booster_mjlab` pins an older mjlab on MuJoCo 3.11; `pyproject.toml` overrides
  it with mjlab's main branch (MuJoCo 4.0), which runs its K1 tasks unchanged.

All of our own changes to the booster_mjlab task are in `_solo_changes()` in
`k1_walk/env_cfg.py`.
