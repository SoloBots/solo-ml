"""Checkpoints as models in MLflow, so that later tests can attach their scores to each one.

A training run registers the ONNX export of every checkpoint it saves
(:func:`register_checkpoint`). They are listed in the "Models" tab of the run's experiment,
named ``<run name>_<iteration>``. A test finds them with :func:`checkpoints` and logs its results with
``mlflow.log_metrics(..., model_id=...)``.

Only the ``policy.onnx`` is stored in the model, byte for byte what the run exported. The
``.pt`` file to continue training from stays in the run's ``checkpoints/``.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from mlflow import MlflowClient
from mlflow.entities import LoggedModel, LoggedModelOutput, Run
from mlflow.utils.mlflow_tags import MLFLOW_SOURCE_NAME, MLFLOW_USER

if TYPE_CHECKING:
    import onnx

MODEL_TYPE = "checkpoint"
POLICY_FILE = "policy.onnx"
# MLflow refuses model names with these.
_NOT_IN_NAMES = re.compile(r"""[/:.%"']""")
_CHECKPOINT = re.compile(r"checkpoints/model_(\d+)\.pt")
# RSL-RL's observation normalizer divides by the standard deviation plus this.
_NORMALIZER_EPS = 1e-2


def logged_from(run: Run) -> str | None:
    """Where the run trained: ``<MLflow user>_hpc`` for a Slurm job, otherwise the hostname.

    MLflow shows it as "Logged from". It comes from the run's tags, so it is also right for
    a checkpoint that a test registers later on another machine.
    """
    tags = run.data.tags
    if tags.get("solo.slurm_job_id"):
        return f"{tags.get(MLFLOW_USER, 'unknown')}_hpc"
    return tags.get("solo.host")


def register_checkpoint(run: Run, policy: str | Path, iteration: int) -> str:
    """Registers ``policy`` (an ONNX file) as the run's model of ``iteration``; returns the model id."""
    client = MlflowClient()
    run = client.get_run(run.info.run_id)  # the active run object does not have all tags
    tags = {key: run.data.tags[key] for key in ("solo.task", "solo.run_id") if key in run.data.tags}
    if source := logged_from(run):
        tags[MLFLOW_SOURCE_NAME] = source
    model = client.create_logged_model(
        experiment_id=run.info.experiment_id,
        name=f"{_NOT_IN_NAMES.sub('-', run.info.run_name)}_{iteration}",
        source_run_id=run.info.run_id,
        params={"iteration": str(iteration)},
        tags=tags,
        model_type=MODEL_TYPE,
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / POLICY_FILE
            copy.write_bytes(Path(policy).read_bytes())
            client.log_model_artifact(model.model_id, str(copy))
    except BaseException:
        client.finalize_logged_model(model.model_id, "FAILED")
        raise
    client.finalize_logged_model(model.model_id, "READY")
    client.log_outputs(run.info.run_id, [LoggedModelOutput(model.model_id, step=iteration)])
    return model.model_id


def checkpoints(run: Run) -> dict[int, LoggedModel]:
    """The registered checkpoints of a run by iteration, in order."""
    client = MlflowClient()
    found: dict[int, LoggedModel] = {}
    token = None
    while True:
        page = client.search_logged_models(
            [run.info.experiment_id], filter_string=f"source_run_id = '{run.info.run_id}'", page_token=token
        )
        for model in page:
            if model.model_type != MODEL_TYPE or str(model.status) != "READY":
                continue
            iteration = int(model.params["iteration"])
            # A requeued job saves the checkpoint it resumed from again: the newest counts,
            # like the .pt file, which it overwrites.
            if iteration not in found or model.creation_timestamp > found[iteration].creation_timestamp:
                found[iteration] = model
        token = page.token
        if not token:
            return dict(sorted(found.items()))


def register_missing(run: Run, complete: Callable[[onnx.ModelProto], None] | None = None) -> list[int]:
    """Registers checkpoints that the run saved without registering them.

    That is, runs of older code, also while they are still training. Their ONNX files were
    not kept, only ``checkpoints/model_<n>.pt`` and one ONNX file: the final
    ``policy/policy.onnx``, or until the training ends the latest export in ``checkpoints/``.
    All checkpoints of a run share the network and the metadata, so each one is that file
    with the checkpoint's weights in it. That is checked with the checkpoint the file came
    from, which must give exactly the same file.

    ``complete`` can add metadata that the export in ``checkpoints/`` does not have yet.
    """
    client = MlflowClient()
    run_id = run.info.run_id

    def saved() -> list[int]:
        listed = [_CHECKPOINT.fullmatch(item.path) for item in client.list_artifacts(run_id, "checkpoints")]
        return sorted(int(match[1]) for match in listed if match)

    if set(saved()) <= checkpoints(run).keys():
        return []
    exports = [item.path for item in client.list_artifacts(run_id, "policy") if item.path == "policy/policy.onnx"]
    exports += [item.path for item in client.list_artifacts(run_id, "checkpoints") if item.path.endswith(".onnx")]
    if not exports:
        return []

    import onnx

    with tempfile.TemporaryDirectory() as tmp:
        export = onnx.load(client.download_artifacts(run_id, exports[0], tmp))

        def rebuilt(iteration: int) -> onnx.ModelProto:
            path = Path(client.download_artifacts(run_id, f"checkpoints/model_{iteration}.pt", tmp))
            try:
                return _with_weights(export, path)
            finally:
                path.unlink()

        # Listed after the download: a running training may just have saved again. It uploads
        # the .pt file first, so the export belongs to the last checkpoint or the one before.
        iterations = saved()
        if not any(rebuilt(iteration) == export for iteration in reversed(iterations[-2:])):
            raise ValueError(f"no recent checkpoint of run {run_id} matches its {exports[0]}")
        if complete is not None:
            complete(export)
        registered = checkpoints(run)
        missing = [iteration for iteration in iterations if iteration not in registered]
        for iteration in missing:
            policy = Path(tmp) / "rebuilt.onnx"
            onnx.save(rebuilt(iteration), str(policy))
            register_checkpoint(run, policy, iteration)
    return missing


def _with_weights(policy, checkpoint: Path):
    """A copy of the ONNX ``policy`` with the actor weights of an RSL-RL checkpoint."""
    import onnx
    import torch
    from onnx import numpy_helper

    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["actor_state_dict"]
    result = onnx.ModelProto()
    result.CopyFrom(policy)
    for tensor in result.graph.initializer:
        if tensor.name in weights:
            value = weights[tensor.name]
        elif "obs_normalizer._std" in weights and tuple(tensor.dims) == tuple(weights["obs_normalizer._std"].shape):
            value = weights["obs_normalizer._std"] + _NORMALIZER_EPS
        else:
            raise ValueError(f"no weights for {tensor.name} in {checkpoint.name}")
        value = value.numpy()
        if tuple(tensor.dims) != value.shape:
            raise ValueError(f"{tensor.name} has another shape in {checkpoint.name}")
        tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))
    return result
