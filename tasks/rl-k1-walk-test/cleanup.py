"""Finds the checkpoints of a tested run that are clearly not the best, and deletes their models.

A checkpoint goes only if another one of the same run beats it:

* it is at least as good in everything that METRICS lists, give or take a negligible amount, and
* it is clearly better in at least one of them: by more than chance explains.

So a checkpoint that is worse on flat ground but better on rough ground stays. The best, the
latest and the ones marked with ``--keep`` always stay, and so do untested ones.

Both are compared episode by episode, because all checkpoints walked the same ones. The
errors only count where both kept walking: after a fall there is nothing to measure.
"""

from __future__ import annotations

import csv
import tempfile
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mlflow import MlflowClient
from mlflow.entities import Run

from solo_ml_common import models

KEEP_TAG = "solo.keep"
CLEARLY = 3.0  # standard errors
Episodes = dict[tuple, dict[str, str]]  # one checkpoint's rows of episodes.csv


@dataclass(frozen=True)
class Metric:
    name: str
    value: Callable[[dict[str, str]], float | None]  # None: this episode does not count
    better: int  # 1: higher is better, -1: lower is better
    negligible: float
    text: str  # how to print a value


def _score(terrain: str) -> Callable[[dict[str, str]], float | None]:
    return lambda row: float(row["score"]) if row["terrain"] == terrain else None


def _error(column: str) -> Callable[[dict[str, str]], float | None]:
    return lambda row: float(row[column]) if not row["fell_at_s"] and row[column] else None


METRICS = [
    Metric("flat score", _score("flat"), 1, 1.0, "{:.0f}"),
    Metric("rough score", _score("rough"), 1, 1.0, "{:.0f}"),
    Metric("falls", lambda row: float(bool(row["fell_at_s"])), -1, 0.01, "{:.0%}"),
    Metric("speed error", _error("error_speed"), -1, 0.01, "{:.2f} m/s"),
    Metric("turning error", _error("error_turn"), -1, 0.02, "{:.2f} rad/s"),
]


def compare(metric: Metric, a: Episodes, b: Episodes) -> tuple[float, float, float, float] | None:
    """Means of ``a`` and ``b``, how much better ``a`` is, and the standard error of that."""
    pairs: dict[tuple, dict[tuple, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for key in a.keys() & b.keys():
        va, vb = metric.value(a[key]), metric.value(b[key])
        if va is not None and vb is not None:
            row = a[key]
            pairs[row["terrain"], row["group"]][row["command"]].append((va, vb))
    if not pairs:
        return None
    means, variance_factor, squares, freedom = [], 0.0, 0.0, 0
    for commands in pairs.values():  # each kind of command counts the same, as in the score
        values = np.array([pair for command in commands.values() for pair in command])
        means.append(values.mean(axis=0))
        variance_factor += 1 / (len(pairs) ** 2 * len(values))
        # Chance is what differs between the seeds of the same command.
        for command in commands.values():
            difference = np.array([va - vb for va, vb in command])
            squares += float(((difference - difference.mean()) ** 2).sum())
            freedom += len(difference) - 1
    mean_a, mean_b = np.mean(means, axis=0)
    error = np.sqrt(squares / freedom * variance_factor) if freedom else np.inf
    return mean_a, mean_b, metric.better * (mean_a - mean_b), error


def beats(a: Episodes, b: Episodes) -> str | None:
    """Why checkpoint ``a`` makes ``b`` superfluous, or None if it does not."""
    reasons = []
    for metric in METRICS:
        result = compare(metric, a, b)
        if result is None:
            continue
        mean_a, mean_b, gain, error = result
        if gain < -metric.negligible:
            return None
        if gain > max(metric.negligible, CLEARLY * error):
            reasons.append(f"{metric.name} {metric.text.format(mean_b)} instead of {metric.text.format(mean_a)}")
    return ", ".join(reasons) or None


def choose(tested: dict[int, Episodes], protected: set[int]) -> dict[int, tuple[int, str]]:
    """The iterations to delete, each with the kept iteration that beats it and why."""

    def score(iteration: int) -> float:
        return float(np.mean([float(row["score"]) for row in tested[iteration].values() if row["round"] == "test"]))

    kept: list[int] = []
    delete = {}
    for iteration in sorted(tested, key=score, reverse=True):
        # Only kept ones count, so that whatever beats a deleted checkpoint is still there.
        found = ((other, beats(tested[other], tested[iteration])) for other in kept)
        winner = next(((other, why) for other, why in found if why), None)
        if winner is None or iteration in protected:
            kept.append(iteration)
        else:
            delete[iteration] = winner
    return delete


def read_episodes(path: Path) -> dict[int, Episodes]:
    tested: dict[int, Episodes] = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["round"], row["terrain"], row["group"], row["command"], row["seed"])
            tested[int(row["iteration"])][key] = row
    return dict(tested)


def clean(run: Run, keep: list[int], delete: bool) -> None:
    """Prints which models of ``run`` are superfluous and deletes them if ``delete``."""
    client = MlflowClient()
    registered = models.checkpoints(run)
    if unknown := sorted(set(keep) - registered.keys()):
        raise SystemExit(f"--keep: the run has no model of iteration {', '.join(map(str, unknown))}")
    for iteration in keep:
        client.set_logged_model_tags(registered[iteration].model_id, {KEEP_TAG: "true"})

    tables = sorted(item.path for item in client.list_artifacts(run.info.run_id, "velocity_test"))
    if not tables:
        raise SystemExit("this run has not been tested yet, so there is nothing to compare")
    with tempfile.TemporaryDirectory() as tmp:
        episodes = read_episodes(Path(client.download_artifacts(run.info.run_id, tables[-1], tmp)))
    tested = {iteration: rows for iteration, rows in episodes.items() if iteration in registered}

    reasons = {}
    for iteration, model in registered.items():
        if iteration not in tested:
            reasons[iteration] = "not tested yet"
        if model.tags.get(KEEP_TAG) == "true" or iteration in keep:
            reasons[iteration] = "marked with --keep"
    if registered:
        reasons[max(registered)] = "the latest"
    best = client.get_run(run.info.run_id).data.tags.get("solo.best_iteration")
    if best is not None:
        reasons[int(best)] = "the best"

    superfluous = choose(tested, set(reasons))
    print(f"[cleanup] compared with {tables[-1]}")
    for iteration in registered:
        if iteration in superfluous:
            winner, why = superfluous[iteration]
            print(f"[cleanup] delete {iteration}: {winner} beats it ({why})")
        else:
            print(f"[cleanup] keep   {iteration}: {reasons.get(iteration, 'nothing beats it')}")
    if not superfluous:
        print("[cleanup] nothing to delete")
    elif delete:
        models.delete_checkpoints(run, superfluous)
        print(f"[cleanup] deleted {len(superfluous)} of {len(registered)} models")
    else:
        print(f"[cleanup] nothing deleted yet: with --delete, {len(superfluous)} of {len(registered)} models go")
