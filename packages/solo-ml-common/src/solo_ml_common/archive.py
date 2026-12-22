"""Saves everything a Slurm job leaves in its run folder to its MLflow run.

``solo ml run`` gives each job a folder on lustre. After this ran successfully, that folder
can be deleted: the MLflow run then holds

* ``code/snapshot.tar.gz``  the code as it was submitted, uncommitted changes and uv.lock
  included, and ``code/inputs.txt``, a list of the uploaded input files (see below);
* ``checkpoints/``, ``policy/``, ``config/``, ... whatever the training logged itself;
* ``outputs/``              every other file the job wrote in its task folder;
* ``job/``                  ``train.log``, ``job.sbatch`` and solo's marker files.

``start_run`` logs the code when the job starts. The job script runs :func:`archive` when the
job ends, however it ended::

    python -m solo_ml_common.save_run RUN_DIR

It uploads each file whose content is not in MLflow yet, then compares what MLflow lists
with the folder. The result is the MLflow tag ``solo.run_folder_saved`` and the exit code
(0: saved). It can be run again at any time, also for runs from before this module existed.

Not uploaded: the ``.venv`` (uv.lock rebuilds it) and the task's ``[files] include``, which
are copies of files on the machine that submitted the job, such as ``dataset/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

import mlflow
from mlflow import MlflowClient

SAVED_TAG = "solo.run_folder_saved"
STATE_DIR = ".solo-mlflow"
RESULTS_FILE = "results_in"
# Written by the job script before anything else runs: the files that solo uploaded.
SUBMITTED_FILES = ".solo-files"
LOG_FILE = "train.log"
JOB_FILES = {LOG_FILE, "job.sbatch", ".solo-run.toml", ".solo-exit"}
SKIPPED_DIRS = {".venv", "__pycache__", STATE_DIR}
SNAPSHOT = "code/snapshot.tar.gz"
INPUTS = "code/inputs.txt"
MAX_PROBLEMS = 5

_lock = threading.Lock()


def run_dir_from_env() -> Path | None:
    """The run folder of this Slurm job, or None when running locally."""
    path = os.environ.get("SOLO_RUN_DIR")
    return Path(path).resolve() if path else None


def read_run_id(run_dir: Path) -> str | None:
    path = run_dir / STATE_DIR / "run_id"
    return path.read_text().strip() if path.exists() else None


def write_run_id(run_dir: Path, run_id: str) -> None:
    state = run_dir / STATE_DIR
    state.mkdir(exist_ok=True)
    if read_run_id(run_dir) != run_id:
        # What was uploaded to another MLflow run says nothing about this one.
        (state / "uploads.jsonl").unlink(missing_ok=True)
        (state / "run_id").write_text(run_id + "\n")


def results_are_in(run_id: str) -> None:
    """For a job without an MLflow run of its own that logged all its results to run ``run_id``.

    Its run folder then has nothing left to save.
    """
    if run_dir := run_dir_from_env():
        (run_dir / STATE_DIR).mkdir(exist_ok=True)
        (run_dir / STATE_DIR / RESULTS_FILE).write_text(run_id + "\n", encoding="utf-8")


def upload(run_id: str, path: str | Path, artifact_dir: str) -> None:
    """Logs a file and, in a Slurm job, remembers its hash so it is not uploaded twice."""
    path = Path(path)
    run_dir = run_dir_from_env()
    if run_dir is None:
        MlflowClient().log_artifact(run_id, str(path), artifact_dir)
    else:
        _upload(run_dir, run_id, path, artifact_dir)


def _upload(run_dir: Path, run_id: str, path: Path, artifact_dir: str) -> tuple[str, dict]:
    entry = {"size": path.stat().st_size, "sha256": _sha256(path)}
    MlflowClient().log_artifact(run_id, str(path), artifact_dir)
    name = f"{artifact_dir}/{path.name}"
    try:
        _remember(run_dir, name, entry)
    except OSError as err:
        # The file is safe; the archive will compare it with MLflow by content instead.
        print(f"[solo-ml] could not note the upload of {name}: {err}")
    return name, entry


def _remember(run_dir: Path, name: str, entry: dict) -> None:
    state = run_dir / STATE_DIR
    with _lock:
        state.mkdir(exist_ok=True)
        with open(state / "uploads.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"artifact": name, **entry}) + "\n")


def _remembered(run_dir: Path) -> dict[str, dict]:
    uploads = {}
    path = run_dir / STATE_DIR / "uploads.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                uploads[entry["artifact"]] = {"size": entry["size"], "sha256": entry["sha256"]}
            except (ValueError, KeyError):
                pass  # a line cut off by a kill: that file is checked against MLflow instead
    return uploads


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _list_artifacts(run_id: str) -> dict[str, int]:
    """All files of the MLflow run with their sizes."""
    client = MlflowClient()
    files: dict[str, int] = {}
    folders: list[str | None] = [None]
    while folders:
        for item in client.list_artifacts(run_id, folders.pop()):
            if item.is_dir:
                folders.append(item.path)
            else:
                files[item.path] = item.file_size or 0
    return files


def _task_dir(run_dir: Path) -> Path:
    """``tasks/<name>`` in the run folder; the run folder is ``runs/<name>/<run id>``."""
    return run_dir / "tasks" / run_dir.parent.name


def _input_paths(run_dir: Path) -> list[Path]:
    """The task's ``[files] include``: data copied from the machine that submitted the job."""
    config = _task_dir(run_dir) / "task.toml"
    if not config.exists():
        return []
    include = tomllib.loads(config.read_text(encoding="utf-8")).get("files", {}).get("include", [])
    return [_task_dir(run_dir) / path for path in include]


def _submitted_files(run_dir: Path) -> list[str]:
    path = run_dir / SUBMITTED_FILES
    if not path.exists():
        return []
    names = (line.removeprefix("./") for line in path.read_text(encoding="utf-8").splitlines())
    skipped = JOB_FILES | {SUBMITTED_FILES}
    return [n for n in names if n not in skipped and not SKIPPED_DIRS & set(PurePosixPath(n).parts)]


def log_code(run_dir: Path, run_id: str) -> dict[str, dict]:
    """Logs the submitted code and the list of input files, once per MLflow run.

    Returns both artifacts with their size and hash (no list if there are no inputs).
    """
    submitted = _submitted_files(run_dir)
    if not submitted:
        return {}
    inputs = _input_paths(run_dir)
    needed = [SNAPSHOT]
    if any((run_dir / name).is_relative_to(p) for name in submitted for p in inputs):
        needed.append(INPUTS)
    known = _remembered(run_dir)
    logged = {name: known[name] for name in needed if name in known}
    if len(logged) == len(needed):
        return logged
    with tempfile.TemporaryDirectory() as tmp:
        archive, listing = Path(tmp) / Path(SNAPSHOT).name, Path(tmp) / Path(INPUTS).name
        with tarfile.open(archive, "w:gz") as tar, open(listing, "w", encoding="utf-8") as out:
            for name in submitted:
                path = run_dir / name
                if any(path.is_relative_to(p) for p in inputs):
                    out.write(f"{path.stat().st_size}\t{name}\n")
                else:
                    tar.add(path, arcname=name)
        for name, path in ((SNAPSHOT, archive), (INPUTS, listing)):
            if name in needed and name not in logged:
                logged[name] = _upload(run_dir, run_id, path, "code")[1]
    return logged


def _files_to_save(run_dir: Path) -> dict[Path, str]:
    """The files the job wrote (and the job files), with the MLflow folder each belongs in."""
    task_dir = _task_dir(run_dir)
    inputs = _input_paths(run_dir)
    submitted = set(_submitted_files(run_dir))
    started = (run_dir / SUBMITTED_FILES).stat().st_mtime_ns if submitted else 0

    def fail(err: OSError) -> None:
        raise err  # an unreadable folder must not look like an empty one

    files = {}
    for folder, dirs, names in os.walk(run_dir, onerror=fail):
        dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS)
        for name in sorted(names):
            path = Path(folder) / name
            rel = path.relative_to(run_dir)
            if path.is_symlink() or not path.is_file() or str(rel) in (LOG_FILE, SUBMITTED_FILES):
                continue
            is_input = any(path.is_relative_to(p) for p in inputs)
            if rel.as_posix() in submitted:
                # In the snapshot (or an input), unless the job changed it.
                if path.stat().st_mtime_ns <= started:
                    continue
            elif is_input and not submitted:
                continue  # a run without a file list: inputs can't be told from new files
            inside_task = path.is_relative_to(task_dir)
            base = path.relative_to(task_dir) if inside_task else rel
            target = PurePosixPath("outputs" if inside_task else "job", base.parent).as_posix()
            if inside_task and base.parent == Path("logs", run_dir.name):
                # Where training logs these itself, and where --init-from looks for them.
                if path.match("model_*.pt"):
                    target = "checkpoints"
                elif name == "policy.onnx":
                    target = "policy"
            files[path] = target
    return files


def _same_content(run_id: str, artifact: str, sha256: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        return _sha256(Path(MlflowClient().download_artifacts(run_id, artifact, tmp))) == sha256


def _save_file(
    run_dir: Path, run_id: str, path: Path, folder: str, known: dict, listed: dict, targets: set
) -> tuple[str, dict]:
    """Makes sure the file's content is in MLflow; returns where, and its size and hash.

    Artifacts in ``targets`` belong to a file of their own, which may replace them in this
    pass, so only that file can rely on them.
    """
    others = targets - {f"{folder}/{path.name}"}
    entry = {"size": path.stat().st_size, "sha256": _sha256(path)}
    for name, other in known.items():
        if name not in others and other == entry and listed.get(name) == entry["size"]:
            return name, entry
    # Logged by something that does not remember it: compare the content itself.
    for name, size in listed.items():
        if name not in known and name not in others and size == entry["size"] and PurePosixPath(name).name == path.name:
            if _same_content(run_id, name, entry["sha256"]):
                _remember(run_dir, name, entry)
                return name, entry
    return _upload(run_dir, run_id, path, folder)


def _local_path(uri: str) -> Path | None:
    """The folder a file store or artifact URI points to; None if it is on a server."""
    parsed = urlparse(uri)
    if parsed.scheme in ("", "file"):
        return Path(unquote(parsed.path)).resolve()
    return None


def _storage_problem(run_dir: Path, run_id: str) -> str | None:
    """Why data in this MLflow run would not survive deleting the run folder, if so."""
    tracking = _local_path(mlflow.get_tracking_uri())
    artifacts = _local_path(MlflowClient().get_run(run_id).info.artifact_uri)
    if tracking is not None and tracking.is_relative_to(run_dir):
        return "MLflow writes into the run folder itself (is MLFLOW_TRACKING_URI set?)"
    if artifacts is not None and (tracking is None or artifacts.is_relative_to(run_dir)):
        return (
            f"the MLflow server makes clients store artifacts in the local folder {artifacts}; "
            "start it with --artifacts-destination so that they go to the server"
        )
    return None


def _find_run(run_dir: Path) -> str | None:
    """The MLflow run of a run folder; older folders are looked up by their solo run id."""
    if run_id := read_run_id(run_dir):
        return run_id
    task, solo_id = run_dir.parent.name, run_dir.name
    experiment = mlflow.get_experiment_by_name(os.environ.get("MLFLOW_EXPERIMENT_NAME", task))
    if experiment is None:
        return None
    runs = MlflowClient().search_runs(
        [experiment.experiment_id],
        f"tags.`solo.run_id` = '{solo_id}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def mark_unsaved(run_dir: Path) -> None:
    """Clears the saved tag when a requeued job starts writing to its run folder again."""
    if run_id := read_run_id(run_dir.resolve()):
        MlflowClient().set_tag(run_id, SAVED_TAG, "false")


def archive(run_dir: Path) -> bool:
    """Uploads what is missing and returns whether the run folder can be deleted."""
    run_dir = run_dir.resolve()
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        print("[solo-ml] NOT SAVED: MLFLOW_TRACKING_URI is not set, this run is only in", run_dir)
        return False
    if (results := run_dir / STATE_DIR / RESULTS_FILE).is_file():
        print(f"[solo-ml] all results are in MLflow run {results.read_text(encoding='utf-8').strip()}")
        return True
    run_id = _find_run(run_dir)
    if run_id is None:
        print("[solo-ml] NOT SAVED: this job never started an MLflow run, its log is only in", run_dir)
        return False

    client = MlflowClient()
    problems: list[str] = []
    saved: dict[str, dict] = {}
    client.set_tag(run_id, SAVED_TAG, "false")
    if problem := _storage_problem(run_dir, run_id):
        problems.append(problem)
    else:
        write_run_id(run_dir, run_id)
        try:
            saved.update(log_code(run_dir, run_id))
        except Exception as err:
            problems.append(f"code snapshot: {err}")
        known, listed = _remembered(run_dir), _list_artifacts(run_id)
        files = _files_to_save(run_dir)
        targets = {f"{folder}/{path.name}" for path, folder in files.items()} | {f"job/{LOG_FILE}"}

        def save(item: tuple[Path, str]) -> None:
            path, folder = item
            if len(problems) >= MAX_PROBLEMS:
                return  # not saved anyway: don't wait for the retries of every other file
            try:
                name, entry = _save_file(run_dir, run_id, path, folder, known, listed, targets)
                saved[name] = entry
            except Exception as err:
                problems.append(f"{path.relative_to(run_dir)}: {err}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(save, files.items()))

        listed = _list_artifacts(run_id)
        for name, entry in saved.items():
            if listed.get(name) != entry["size"]:
                problems.append(f"{name}: MLflow does not have the complete file")

    if problems:
        print(f"[solo-ml] NOT SAVED, keep {run_dir}. {len(problems)} problem(s):")
        for problem in problems:
            print(f"[solo-ml]   {problem}")
    else:
        print(f"[solo-ml] {len(saved)} file(s) checked, everything is in MLflow run {run_id}")
    sys.stdout.flush()

    # Last, so that it contains the lines above. The job may still be writing to it.
    log = run_dir / LOG_FILE
    if log.exists() and _storage_problem(run_dir, run_id) is None:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(shutil.copy(log, tmp))
            client.log_artifact(run_id, str(copy), "job")
            if _list_artifacts(run_id).get(f"job/{LOG_FILE}") != copy.stat().st_size:
                problems.append(LOG_FILE)
                print(f"[solo-ml] NOT SAVED, keep {run_dir}: {LOG_FILE} is incomplete in MLflow")
    if not problems:
        client.set_tag(run_id, SAVED_TAG, "true")
    return not problems
