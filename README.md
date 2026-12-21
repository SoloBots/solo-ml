# Machine Learning Projects

Repo contains everything needed to train vision, audio and RL models running on Booster K1

## Layout

```text
solo-ml.toml              defaults for every task (Slurm partition, template, excludes)
slurm/job.sbatch          shared sbatch template, rendered by `solo ml run`
packages/solo-ml-common/  shared helpers: MLflow setup, RSL-RL -> MLflow log writer
packages/k1-tasks/        Booster K1 get-up and kick environments (mjlab)
tasks/<name>/             one folder per task: task.toml, pyproject.toml, uv.lock, code
tests/                    experiments
```

Tasks in `tasks/`:

| Task                   | What it does                                               |
| ---------------------- | ---------------------------------------------------------- |
| `rl-k1-walk`           | Booster K1 walking from velocity commands (mjlab PPO), see its [README](tasks/rl-k1-walk/README.md) |
| `rl-k1-getup-front`    | Booster K1 getting up from its front (mjlab PPO, B-Human keyframes), see [k1-tasks](packages/k1-tasks/README.md) |
| `rl-k1-getup-back`     | Booster K1 getting up from its back (mjlab PPO, B-Human keyframes), see [k1-tasks](packages/k1-tasks/README.md) |
| `rl-k1-kick`           | Booster K1 walking to a ball and kicking it (mjlab PPO, B-Human stages), see [k1-tasks](packages/k1-tasks/README.md) |
| `sam3-segment`         | SAM 3 segmentation of your own images by text prompt, see its [README](tasks/sam3-segment/README.md) |

The dummies are for testing the workflow, small and fast:

| Task                   | What it does                                               |
| ---------------------- | ---------------------------------------------------------- |
| `yolo-ball-dummy`      | Ultralytics YOLO11n detection on coco8                     |
| `yolo-seg-dummy`       | Ultralytics YOLO11n-seg segmentation on coco8-seg          |
| `rl-cartpole-dummy`    | mjlab cartpole balance, a few PPO iterations               |
| `rl-g1-velocity-dummy` | mjlab flat velocity tracking on the Unitree G1, short run  |

## Training on the HPC cluster

Use [`solo ml`](https://solobots.github.io/solo-docs/solo-cli/ml/) from
[solo-cli](https://github.com/SoloBots/solo-cli):

```sh
solo ml setup                     # once: cluster login, lustre folder, MLflow URI
solo ml run yolo-ball-dummy       # upload a snapshot of this repo and sbatch the task
solo ml logs yolo-ball-dummy -f   # follow train.log
solo ml status                    # all runs and their Slurm state
solo ml clean                     # delete old finished runs
```

Every run gets its own folder `<root>/runs/<task>/<date>-<commit>/` on lustre
with a copy of the code, its own `.venv` (from `uv sync --frozen`, hard-linked
from the uv cache) and `train.log`.

## Running a task locally

```sh
cd tasks/rl-cartpole-dummy
uv run python train.py --iterations 3 --num-envs 16
```

Without a GPU the RL tasks run on the CPU (slowly). Set `MUJOCO_GL=disable` if
there is no EGL on your machine.

## MLflow

Tasks log to MLflow. The server comes from `MLFLOW_TRACKING_URI`, which
`solo ml run` exports from `[hpc.env]` in solo's config. Credentials go in
`~/.config/solo-ml/env` on the cluster (`MLFLOW_TRACKING_USERNAME=...`,
`MLFLOW_TRACKING_PASSWORD=...`), never in this repository. Without
`MLFLOW_TRACKING_URI`, runs are written to `mlruns/` next to the task.

Each MLflow run is named after the solo run id and tagged with `solo.task`,
`solo.run_id`, `solo.git_sha` and `solo.slurm_job_id`; the experiment is the
task name.

## Adding a task

1. Copy a dummy task folder in `tasks/` and rename it.
2. Change `name` in `pyproject.toml`, edit `train.py`, add dependencies with
   `uv add <package>` inside the folder (this updates `uv.lock`, which the job
   needs).
3. Set `description`, `command` and `[slurm]` resources in `task.toml`.
4. Check it with `solo ml run <task> --dry-run`, then submit it.
