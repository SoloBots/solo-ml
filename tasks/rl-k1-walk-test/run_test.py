"""Tests every checkpoint of a rl-k1-walk run and logs the scores to MLflow.

The checkpoints are models in MLflow (registered while training). Each one walks through
the same episodes (velocity_test.py). The best ones and the latest are then tested again
with new seeds, because the best of 40 scores is partly luck.

The scores are logged in this test's own MLflow run, over the training iteration, and each
is linked to its checkpoint, so the "Models" tab of the experiment rl-k1-walk can sort the
checkpoints of all runs by them.

    python run_test.py                              # the newest run started with solo that has checkpoints
    python run_test.py --run 20261222-1512          # a run: solo's run id (or its start) or MLflow's
    python run_test.py --policy path/to/policy.onnx # one file, nothing from MLflow
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import mlflow
import numpy as np
from mlflow import MlflowClient
from mlflow.entities import Run, RunTag

from solo_ml_common import archive, models, start_run

TASK = "rl-k1-walk-test"
WALK_TASK = "rl-k1-walk"
FIRST_SEED, FIRST_RETEST_SEED = 0, 1000
FIELDS = ["round", "iteration", "terrain", "group", "command", "seed", "fell_at_s", "score"]
FIELDS += ["error_speed", "error_x", "error_y", "error_turn"]


def find_run(name: str | None) -> Run:
    """The training run to test, by MLflow id, solo's run id or the start of it, or the newest."""
    client = MlflowClient()
    if name and re.fullmatch(r"[0-9a-f]{32}", name):
        return client.get_run(name)
    experiment = client.get_experiment_by_name(WALK_TASK)
    if experiment is None:
        sys.exit(f"{mlflow.get_tracking_uri()} has no experiment {WALK_TASK}, so there is nothing to test")
    search = {"experiment_ids": [experiment.experiment_id], "order_by": ["attributes.start_time DESC"]}
    if name:
        name = name.removeprefix(f"{WALK_TASK}/")
        if not re.fullmatch(r"[\w.-]+", name):
            sys.exit(f"{name!r} is not a run id")
        runs = client.search_runs(filter_string=f"tags.`solo.run_id` LIKE '{name}%'", max_results=50, **search)
        if len(runs) != 1:
            found = ", ".join(run.data.tags["solo.run_id"] for run in runs) or "none"
            sys.exit(f"--run {name} must name one run of {WALK_TASK}, found: {found}")
        return runs[0]
    # Like `solo ml promote`, this leaves out trainings started without solo ("local").
    token = None
    while True:
        page = client.search_runs(filter_string="tags.`solo.run_id` != 'local'", page_token=token, **search)
        for run in page:
            if models.checkpoints(run) or client.list_artifacts(run.info.run_id, "checkpoints"):
                return run
        token = page.token
        if not token:
            sys.exit(f"no run of {WALK_TASK} started with solo has checkpoints in MLflow (--run can name any run)")


def fetch_policies(run: Run, folder: Path) -> tuple[dict[int, str], dict[int, str]]:
    """Downloads the run's policies. Returns their files and model ids by iteration."""
    added = models.register_missing(run)
    if added:
        print(f"[test] registered {len(added)} checkpoint(s) that the run had only saved as .pt files")
    files, ids = {}, {}
    for iteration, model in models.checkpoints(run).items():
        target = folder / str(iteration)
        target.mkdir()
        mlflow.artifacts.download_artifacts(f"models:/{model.model_id}", dst_path=str(target))
        files[iteration] = str(target / models.POLICY_FILE)
        ids[iteration] = model.model_id
    if not files:
        sys.exit("the run has no checkpoints to test in MLflow yet")
    return files, ids


def _work(job: tuple[int, str, str, list[int]]) -> tuple[int, list[dict]]:
    from velocity_test import test_policy

    iteration, path, terrain, seeds = job
    return iteration, test_policy(path, terrain, seeds)


def run_tests(pool, files: dict[int, str], seeds: list[int], prefix: str, ids: dict[int, str]) -> dict[int, list[dict]]:
    """Tests all ``files`` and logs each one's metrics as soon as it is done."""
    from velocity_test import TERRAINS, summarize

    done: dict[int, list[dict]] = defaultdict(list)
    jobs = [(iteration, path, terrain, seeds) for iteration, path in files.items() for terrain in TERRAINS]
    finished = 0
    for iteration, episodes in pool.imap_unordered(_work, jobs):
        done[iteration] += episodes
        if {row["terrain"] for row in done[iteration]} != set(TERRAINS):
            continue
        finished += 1
        metrics = summarize(done[iteration])
        mlflow.log_metrics(
            {prefix + key: value for key, value in metrics.items()}, step=iteration, model_id=ids.get(iteration)
        )
        print(
            f"[test] {finished}/{len(files)} iteration {iteration}: score {metrics['score']:.1f} "
            f"(flat {metrics['flat/score']:.1f}, rough {metrics['rough/score']:.1f}), "
            f"falls {metrics['fall_rate']:.0%}",
            flush=True,
        )
    return dict(sorted(done.items()))


def scores(results: dict[int, list[dict]]) -> dict[int, float]:
    from velocity_test import summarize

    return {iteration: summarize(episodes)["score"] for iteration, episodes in results.items()}


def compare_with_latest(results: dict[int, list[dict]]) -> tuple[int, str]:
    """The best iteration and a sentence that says how sure that is."""
    from velocity_test import summarize

    ranked = scores(results)
    best, latest = max(ranked, key=lambda i: (ranked[i], i)), max(ranked)
    if best == latest:
        return best, f"the latest checkpoint, iteration {latest}, is the best (score {ranked[latest]:.1f})"

    def by_seed(iteration: int) -> np.ndarray:
        rows = results[iteration]
        seeds = sorted({row["seed"] for row in rows})
        return np.array([summarize([row for row in rows if row["seed"] == seed])["score"] for seed in seeds])

    # The same seeds give the same episodes, so compare seed by seed.
    difference = by_seed(best) - by_seed(latest)
    uncertainty = 2 * difference.std(ddof=1) / np.sqrt(len(difference)) if len(difference) > 2 else np.inf
    sure = "" if difference.mean() > uncertainty else ", but the difference is within the noise"
    return best, (
        f"iteration {best} is the best (score {ranked[best]:.1f}), "
        f"the latest, {latest}, has {ranked[latest]:.1f}{sure}"
    )


def write_csv(path: Path, rounds: dict[str, dict[int, list[dict]]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for name, results in rounds.items():
            for iteration, episodes in results.items():
                writer.writerows({"round": name, "iteration": iteration, **row} for row in episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--run", help="training run to test (default: the newest one started with solo)")
    what.add_argument("--policy", type=Path, help="test this policy.onnx instead of a run")
    parser.add_argument("--seeds", type=int, default=3, help="episodes per command, ground and checkpoint")
    parser.add_argument("--retest", type=int, default=3, help="how many of the best to test again (0: none)")
    parser.add_argument("--retest-seeds", type=int, default=10)
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.process_cpu_count() or 1)
    parser.add_argument("--workers", type=int, default=cpus)
    args = parser.parse_args()
    if min(args.seeds, args.retest_seeds, args.workers) < 1 or args.retest < 0:
        parser.error("--seeds, --retest-seeds and --workers must be at least 1")

    params = {"seeds": args.seeds}
    trained = None
    if args.policy is not None:
        if not args.policy.is_file():
            sys.exit(f"there is no file {args.policy}")
        params["policy"] = str(args.policy)
    else:
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            sys.exit("MLFLOW_TRACKING_URI is not set, but the checkpoints come from MLflow (or use --policy FILE)")
        trained = find_run(args.run)
        params |= {"retest": args.retest, "retest_seeds": args.retest_seeds}
        params |= {"tested_run": trained.info.run_name, "tested_mlflow_run": trained.info.run_id}

    # Every worker simulates on its own, more threads would only get in each other's way.
    os.environ |= {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with start_run(TASK, params) as run, tempfile.TemporaryDirectory() as tmp:
        if trained is None:
            files, ids = {0: str(args.policy)}, {}
        else:
            print(f"[test] testing {WALK_TASK}/{trained.info.run_name} ({trained.info.run_id})")
            files, ids = fetch_policies(trained, Path(tmp))
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            seeds = list(range(FIRST_SEED, FIRST_SEED + args.seeds))
            rounds = {"test": run_tests(pool, files, seeds, "", ids)}
            if len(files) > 1 and args.retest > 0:
                ranked = scores(rounds["test"])
                again = {*sorted(ranked, key=ranked.__getitem__)[-args.retest :], max(files)}
                print(f"[test] testing iterations {', '.join(map(str, sorted(again)))} again with new seeds")
                seeds = list(range(FIRST_RETEST_SEED, FIRST_RETEST_SEED + args.retest_seeds))
                rounds["retest"] = run_tests(pool, {i: files[i] for i in sorted(again)}, seeds, "retest/", ids)

        table = Path(tmp) / "episodes.csv"
        write_csv(table, rounds)
        archive.upload(run.info.run_id, table, "results")
        if trained is not None:
            best, verdict = compare_with_latest(rounds.get("retest", rounds["test"]))
            if trained.info.status == "RUNNING":
                verdict += "; the training was still running, so later checkpoints are not included"
            print(f"[test] {verdict}")
            client = MlflowClient()
            result = {"solo.best_iteration": str(best), "solo.best_iteration_reason": verdict}
            tags = [RunTag(key, value) for key, value in result.items()]
            client.log_batch(run.info.run_id, tags=tags)
            # In one call, so that the result and the test it came from always belong together.
            client.log_batch(trained.info.run_id, tags=[*tags, RunTag("solo.tested_by", run.info.run_id)])


if __name__ == "__main__":
    main()
