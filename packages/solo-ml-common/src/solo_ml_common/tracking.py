"""MLflow setup that works the same on a laptop and in a Slurm job.

`solo ml run` exports these variables in the job script:

* ``SOLO_TASK``, ``SOLO_RUN_ID``, ``SOLO_RUN_DIR``, ``SOLO_GIT_SHA``
* ``SOLO_DATA_DIR`` (shared dataset folder on lustre)
* ``MLFLOW_EXPERIMENT_NAME`` (the task name)

The tracking server comes from ``MLFLOW_TRACKING_URI`` (plus ``MLFLOW_TRACKING_USERNAME`` /
``MLFLOW_TRACKING_PASSWORD`` or ``MLFLOW_TRACKING_TOKEN`` if the server needs them). It is
never hardcoded: without it MLflow writes to a local ``mlruns/`` folder, which is handy for
trying a task on your own machine.
"""

from __future__ import annotations

import os
import signal
import socket
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import mlflow


def run_info(default_task: str) -> dict[str, str]:
    """Where and what this run is, as reported by `solo ml run` (or sensible local defaults)."""
    return {
        "task": os.environ.get("SOLO_TASK", default_task),
        "run_id": os.environ.get("SOLO_RUN_ID", "local"),
        "git_sha": os.environ.get("SOLO_GIT_SHA", "unknown"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "host": socket.gethostname(),
    }


def data_dir() -> Path:
    """Folder for downloaded datasets, shared by all runs on the cluster."""
    path = Path(os.environ.get("SOLO_DATA_DIR", "datasets")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


class Cancelled(SystemExit):
    """Raised in the main thread when Slurm sends SIGTERM (``scancel`` or the time limit)."""

    def __init__(self) -> None:
        super().__init__(128 + signal.SIGTERM)


def _raise_cancelled(signum, frame) -> None:
    raise Cancelled()


@contextmanager
def start_run(default_task: str, params: dict[str, Any] | None = None) -> Iterator[mlflow.ActiveRun]:
    """Starts an MLflow run named after the solo run id and tagged with Slurm/git metadata.

    Libraries that log to the active run (Ultralytics does) pick this run up automatically.

    If the job is cancelled (``solo ml cancel``, Slurm's time limit) or interrupted with
    Ctrl+C, the run is marked KILLED instead of staying RUNNING forever. Python's default
    SIGTERM handling ends the process at once, before MLflow can close the run, so SIGTERM
    is turned into an exception here.
    """
    info = run_info(default_task)
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        # mlflow-skinny has no SQLite store, so fall back to plain files explicitly.
        local = Path("mlruns").resolve()
        print(f"[solo-ml] MLFLOW_TRACKING_URI is not set, logging to {local}")
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(local.as_uri())
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", info["task"]))

    tags = {f"solo.{key}": value for key, value in info.items() if value}
    main_thread = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _raise_cancelled) if main_thread else None
    run_id = None
    try:
        with mlflow.start_run(run_name=info["run_id"], tags=tags) as run:
            run_id = run.info.run_id
            print(f"[solo-ml] MLflow run {run_id} at {mlflow.get_tracking_uri()}")
            if params:
                mlflow.log_params(params)
            yield run
    except (Cancelled, KeyboardInterrupt):
        # MLflow has already closed the run as FAILED (or not at all, if the signal hit
        # inside its own teardown). Overwrite that by id, with further SIGTERMs ignored.
        if main_thread:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if run_id is not None:
            print("[solo-ml] cancelled, marking the MLflow run KILLED", flush=True)
            if mlflow.active_run() is not None:
                mlflow.end_run("KILLED")
            mlflow.MlflowClient().set_terminated(run_id, "KILLED")
        raise
    finally:
        if main_thread:
            signal.signal(signal.SIGTERM, previous)
