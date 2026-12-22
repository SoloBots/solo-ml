# k1-tasks

Booster K1 get-up and kick environments for mjlab, ported from B-Human's
[IsaacGymRL](https://github.com/bhuman/MachineLearning/tree/master/IsaacGymRL)
(`t1_stand_up.py` / `K1_Stand_Up.yaml` and `t1_ball.py` / `K1_Ball.yaml`). The
tasks `rl-k1-getup-front`, `rl-k1-getup-back` and `rl-k1-kick` use it. It reuses
the walk's motors, gait actions and rewards from `tasks/rl-k1-walk` (added to
`sys.path` by `_walk.py`, so the whole repo must be present, as it is in a
`solo ml run` snapshot).

| mjlab task            | What it trains                                     |
| --------------------- | -------------------------------------------------- |
| `Solo-K1-GetUp-Front` | getting up from lying on the front                 |
| `Solo-K1-GetUp-Back`  | getting up from lying on the back                  |
| `Solo-K1-GetUp`       | both sides in one policy (spare, no task folder)   |
| `Solo-K1-Kick`        | walking to a ball and kicking it as requested      |

```text
getup/keyframes.py   B-Human's front/back GetUpMotion keyframe tables, verbatim
getup/state.py       keyframe progress, speed, fall detection, reset into a keyframe
getup/rewards.py     all of B-Human's stand-up rewards, with their weights in env_cfg.py
kick/ball.py         the ball (0.095 m, 0.29 kg, rolling friction)
kick/state.py        B-Human's kick bookkeeping: kick detection, requests, respawns
kick/params.py       K1_Ball.yaml values and the training stages (--stage)
kick/rewards.py      B-Human's ball rewards; the walking terms come from k1_walk
train.py             the command line every task folder's train.py calls
```

## Get-up

Like B-Human: 22 joint-position actions (clipped to ±3 rad around the default
pose), 73 actor observations including the keyframe progress, and a critic that
also sees the reference pose, base height and linear velocity. Episodes start in a
random keyframe of the motion (20% at the first, lying), with joint and torso noise,
dropped from 0.12 m. The reference advances at a random speed of 1.5-2x and the
episode ends after a fall or once the robot has stood for a while. PPO uses their
aggressive settings (gamma 0.98, clip 0.1, 20 epochs, init std 0.15).

B-Human trains in two passes. The task.toml runs the first (1024 robots, 10k
iterations). Fine-tune from its last checkpoint with:

```sh
python train.py --init-from <first run>/logs/<run id>/model_9999.pt --num-envs 4096 --desired-kl 0.003
```

Each pass needs its own run folder. `solo ml run` gives every run one, but locally
the logs go to `logs/$SOLO_RUN_ID` (default `logs/local`), and a checkpoint already
there wins over `--init-from` (that is how a requeued job resumes). So set a new
`SOLO_RUN_ID` for every pass or stage, and keep it when continuing the same one.

`--init-from` also takes a checkpoint from MLflow, for example after the first run's
folder was deleted: `--init-from runs:/<MLflow run id>/checkpoints/model_9999.pt`.

## Kick

13 actions like the walk (legs plus step frequency) and 58 observations (B-Human's
59 without their constant zero). The ball spawns 0.4-1.5 m away, half of them
rolling, with a request of normal (0.5-20 m) or strong (20 m) range in a random
direction. After three kicks the episode ends as a time-out.

B-Human trains the kick in stages, each starting from the previous one's
checkpoint. Their README's list is renumbered 1-7 here (it has two stage 3s):

```sh
python train.py                                     # stage 1
python train.py --stage 2 --init-from <stage 1 run>/logs/<run id>/model_19999.pt
...                                                 # up to --stage 7
```

Their PPO changes between stages (lower entropy, learning rate or KL) are the
`--desired-kl` and `--std-range` options.

## Differences from B-Human

- Flat ground only: mjlab has no terrain height lookup, so no rough get-up.
- MuJoCo, not PhysX. The ball rolls with a rolling-friction coefficient that
  decelerates it about 0.3 m/s² at 3 m/s (B-Human's value) but a bit less at slow
  speeds.
- Not ported: odometry noise, random ball resets and pushes mid-episode, the heavy
  ball, joint offset and mass randomization from their config (booster_mjlab's own
  randomization stays), the bound and entropy losses, and the symmetry loss (also off
  in their runner for these tasks).
- `play.py` (k1_tasks/play.py, mjlab's viewer, takes policy.onnx or model_n.pt) uses stage 1 kick parameters.
