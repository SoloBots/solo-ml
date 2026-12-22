# rl-k1-walk-test

Tests how well the checkpoints of a [`rl-k1-walk`](../rl-k1-walk/README.md) run follow
velocity commands, in plain MuJoCo with the exported ONNX policies, and logs the scores to
MLflow. It tells you whether the latest checkpoint really is the best one.

```sh
solo ml run rl-k1-walk-test                               # on the cluster: the newest run with checkpoints
solo ml run rl-k1-walk-test -- --run 20261222-1512        # another run: solo's run id (or its start) or MLflow's
solo ml run --local rl-k1-walk-test                       # the same on your own machine
uv run python run_test.py --policy path/to/policy.onnx    # one file, in this folder
```

It runs on the CPU, so the job asks for no GPU. A local run needs `MLFLOW_TRACKING_URI`
(and the login), for example from `[local.env]` in solo's config.toml.

Without `--run`, trainings started directly with `python train.py` are skipped, as in
`solo ml promote`. Give their MLflow run id to test them. While a training is still running,
the test covers the checkpoints saved so far, and the result says so.

## What happens

1. Training registers each checkpoint it saves (every 250 iterations) as a model in
   MLflow, `<run name>_<iteration>`. For runs of older code, the test does it first, from the
   saved `checkpoints/model_<n>.pt` and the run's ONNX file. That works while they train, too.
2. Every checkpoint walks through the same episodes of 10 s: standing, slow, forward,
   fast, backward, sideways, turning, mixed and randomly changing commands, on flat and on
   level 10 rough ground, with 3 seeds (`--seeds`). A seed sets the start pose and the
   sensor noise.
3. The best 3 (`--retest`) and the latest are tested again with 10 new seeds
   (`--retest-seeds`), because the best of 40 scores is partly luck. This decides.

## Results in MLflow

The test has no MLflow run of its own. Everything goes to the training run it tests:

* The **Models** page of the experiment `rl-k1-walk` lists the checkpoints of all runs with
  their scores. Sort by `test/score`. (If it is called "Agent versions", switch from "GenAI"
  to "Model training" at the top left.)
* The training run shows the same metrics over the training iteration, and has each single
  episode in `velocity_test/episodes-<time>.csv`.
* Its tags `solo.best_iteration` and `solo.best_iteration_reason` name the best checkpoint.

Testing a run again adds to the same metrics; the newest value counts. `--policy` only prints
the scores.

| Metric | |
| --- | --- |
| `test/score` | 0 to 100, higher is better. 100: exactly the commanded velocity whenever it is compared (from 1.5 s after each new command) |
| `test/fall_rate` | share of the episodes with a fall, averaged over the kinds of command and grounds, which all count the same |
| `test/error_speed` | mean size of the velocity error, forward and sideways together, m/s |
| `test/error_x`, `test/error_y` | mean absolute error of the forward and the sideways velocity, m/s |
| `test/error_turn` | mean absolute error of the turn rate, rad/s |
| `test/flat/...`, `test/rough/...` | the same for one kind of ground, plus `score_<kind of command>` |
| `retest/...` | the same from the second round |

The errors only cover the time before a fall, so read them together with `test/fall_rate`. In
the score, the time after a fall counts as 0. `velocity_test.py` has the commands and the
exact definition. Scores are only comparable as long as those stay the same.

## Deleting the other models

```sh
solo ml run rl-k1-walk-test --local -- --clean                  # list what would go, and why
solo ml run rl-k1-walk-test --local -- --clean --delete         # delete it
solo ml run rl-k1-walk-test --local -- --clean --keep 750 1500  # never delete these
```

Add `--run` as above for another run than the newest. It uses the results of the run's last
test and takes seconds.

A checkpoint goes only if another one of the same run beats it: at least as good in flat
score, rough score, falls, speed error and turning error, and clearly better in one of them,
by more than chance explains (`cleanup.py` has the exact rule). The best, the latest, those
marked with `--keep` and those not tested yet always stay.

The training run keeps the scores and the `.pt` files. Deleted models stay deleted, also when
the run is tested again. To get them back, remove their iterations from the training run's tag
`solo.deleted_models` and test the run again. Models deleted by hand in MLflow come back with
the next test.

## Using the best checkpoint

`solo ml promote <run>` takes the run's final policy. For another checkpoint, download
`policy.onnx` from the model's artifacts in MLflow and promote the file:

```sh
solo ml promote --file policy.onnx --name rl-k1-walk --run-id <run id>
```
