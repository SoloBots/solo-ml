"""An RSL-RL log writer that sends training metrics to MLflow.

mjlab trains with RSL-RL, which only ships TensorBoard, W&B and Neptune writers. RSL-RL
accepts any :class:`rsl_rl.utils.LogWriter` through ``cfg["logger"]``, so pass::

    agent_cfg["logger"] = {"class_name": "solo_ml_common.rsl_rl_mlflow:MlflowLogWriter"}

and call it inside :func:`solo_ml_common.start_run`, so metrics land in that run.
"""

from __future__ import annotations

import pathlib
import re
from dataclasses import asdict, is_dataclass

import mlflow
from rsl_rl.utils.log_writer import LogWriter

from solo_ml_common.archive import upload

_INVALID = re.compile(r"[^0-9A-Za-z_\-. /]")


class MlflowLogWriter(LogWriter):
    """Buffers the scalars of one iteration and sends them in a single request."""

    def __init__(self, log_dir: str, log_models: bool = True) -> None:
        self.log_dir = log_dir
        self.log_models = log_models
        self._step: int | None = None
        self._pending: dict[str, float] = {}
        if mlflow.active_run() is None:
            mlflow.start_run()
        # The local file store keeps one file per metric, so "Train/mean_reward" and
        # "Train/mean_reward/time" cannot both exist there. Servers group by "/" nicely.
        self._flat_names = mlflow.get_tracking_uri().startswith("file:")

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        if self._step is not None and global_step != self._step:
            self._flush()
        self._step = global_step
        name = _INVALID.sub("_", tag)
        if self._flat_names:
            name = name.replace("/", ".")
        self._pending[name] = float(scalar_value)

    def _flush(self) -> None:
        if self._pending:
            mlflow.log_metrics(self._pending, step=self._step or 0)
            self._pending = {}

    def store_config(self, env_cfg: dict | object, train_cfg: dict) -> None:
        env = asdict(env_cfg) if is_dataclass(env_cfg) and not isinstance(env_cfg, type) else env_cfg
        mlflow.log_dict(train_cfg, "config/agent.json")
        try:
            mlflow.log_dict(env, "config/env.json")  # type: ignore[arg-type]
        except TypeError:
            mlflow.log_text(str(env), "config/env.txt")

    def save_model(self, model_path: str, it: int) -> None:
        if self.log_models:
            upload(mlflow.active_run().info.run_id, model_path, "checkpoints")

    def save_file(self, path: str) -> None:
        upload(mlflow.active_run().info.run_id, path, "files")

    def save_video(self, video: pathlib.Path, it: int) -> None:
        upload(mlflow.active_run().info.run_id, video, "videos")

    def stop(self) -> None:
        self._flush()
