"""A small mjlab + RSL-RL training loop that logs to MLflow instead of W&B.

It mirrors ``mjlab.scripts.train`` but keeps only what the solo-ml tasks need: pick a
registered mjlab task, set the number of envs and iterations, train (optionally
resuming a requeued job from its last checkpoint) and export the policy.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import mlflow

from solo_ml_common.archive import upload

MLFLOW_WRITER = "solo_ml_common.rsl_rl_mlflow:MlflowLogWriter"


def mlflow_logger_cfg(runner_cls: type) -> str | dict[str, str]:
    """The ``logger`` entry that makes RSL-RL log through :class:`MlflowLogWriter`.

    mjlab 1.6 hands ``cfg["logger"]`` to RSL-RL as is, which wants ``{"class_name": ...}``.
    Newer mjlab (MuJoCo 4) wraps any name other than wandb/tensorboard into that dict
    itself, so it must get the bare name.
    """
    import inspect

    from mjlab.rl import MjlabOnPolicyRunner

    wraps = False
    if issubclass(runner_cls, MjlabOnPolicyRunner):
        try:
            wraps = '{"class_name": logger}' in inspect.getsource(MjlabOnPolicyRunner.__init__)
        except (OSError, TypeError):
            pass
    return MLFLOW_WRITER if wraps else {"class_name": MLFLOW_WRITER}


def latest_checkpoint(log_dir: Path) -> Path | None:
    """The ``model_<iteration>.pt`` with the highest iteration in ``log_dir``, if any."""
    checkpoints = [p for p in log_dir.glob("model_*.pt") if p.stem.removeprefix("model_").isdigit()]
    return max(checkpoints, key=lambda p: int(p.stem.removeprefix("model_")), default=None)


def train(
    task_id: str,
    *,
    num_envs: int,
    iterations: int,
    default_task: str,
    seed: int = 42,
    save_interval: int | None = None,
    resume: bool = False,
    init_from: Path | None = None,
    configure: Callable[[object, object], None] | None = None,
    extra_params: dict | None = None,
    restart_curricula: bool = False,
) -> Path:
    """Trains ``task_id`` and returns the folder with the checkpoints and ``policy.onnx``.

    ``iterations`` is the total. With ``resume``, a run that finds checkpoints in its
    log folder (a requeued Slurm job keeps its run id, so it finds its own) loads the
    newest one and only trains the iterations that are left.

    ``init_from`` starts from another run's checkpoint (the weights and optimizer,
    not its iteration count), for training in stages. A resumed run ignores it. It can be
    in MLflow: ``runs:/<MLflow run id>/checkpoints/model_<n>.pt``.
    ``configure(env_cfg, agent_cfg)`` can change the task's configuration first.
    ``extra_params`` are logged to MLflow with the others. ``restart_curricula`` sets
    the step counter back to 0 after ``init_from`` (mjlab restores it from the
    checkpoint), so curricula that go by it start over.
    """
    import mjlab.tasks  # noqa: F401  (registers the built-in tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    from solo_ml_common.tracking import start_run

    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    agent_cfg.seed = seed
    agent_cfg.max_iterations = iterations
    agent_cfg.save_interval = save_interval or max(1, iterations // 2)
    if configure is not None:
        configure(env_cfg, agent_cfg)

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    log_dir = Path("logs") / os.environ.get("SOLO_RUN_ID", "local")
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = latest_checkpoint(log_dir) if resume else None

    params = {
        "mjlab_task": task_id,
        "num_envs": num_envs,
        "iterations": iterations,
        "seed": seed,
        "device": device,
        **(extra_params or {}),
    }
    if checkpoint is not None:
        params["resumed_from"] = checkpoint.name
    elif init_from is not None:
        params["init_from"] = str(init_from)
    with start_run(default_task, params):
        print(f"[solo-ml] training {task_id} on {device} with {num_envs} envs for {iterations} iterations")
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        runner_cfg = asdict(agent_cfg)
        runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
        runner_cfg["logger"] = mlflow_logger_cfg(runner_cls)
        runner = runner_cls(env, runner_cfg, str(log_dir), device)
        if checkpoint is not None:
            print(f"[solo-ml] resuming from {checkpoint}")
            runner.load(str(checkpoint))
        elif init_from is not None:
            print(f"[solo-ml] starting from {init_from}")
            # map_location: a CUDA checkpoint also starts a CPU run.
            runner.load(fetch_checkpoint(init_from), map_location=device)
            runner.current_learning_iteration = 0
            if restart_curricula:
                # mjlab restores the step counter that curricula go by; start them over.
                env.unwrapped.common_step_counter = 0
        remaining = iterations - runner.current_learning_iteration
        try:
            if remaining > 0:
                runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=checkpoint is None)
        except (SystemExit, KeyboardInterrupt):
            # Cancelled: keep the policy of the last save, if there was one.
            if (log_dir / f"{log_dir.name}.onnx").exists():
                export_policy(runner, log_dir)
            raise

        export_policy(runner, log_dir)
        env.close()
    return log_dir


def fetch_checkpoint(source: Path | str) -> str:
    """The local path of a checkpoint, downloaded first if it is a ``runs:/`` URI."""
    if not str(source).startswith("runs:/"):
        return str(source)
    return mlflow.artifacts.download_artifacts(artifact_uri=str(source))


def export_policy(runner, log_dir: Path) -> None:
    """Leaves ``policy.onnx`` in ``log_dir`` and logs it to MLflow under ``policy/``.

    mjlab's runner already exports ``<run name>.onnx`` on every save, with the joint
    names, default pose, PD gains, action scale and observation layout as metadata, which
    is what a player or the robot needs to run the policy. Use that one when it exists.
    """
    policy = log_dir / "policy.onnx"
    exported = log_dir / f"{log_dir.name}.onnx"
    try:
        if exported.exists():
            shutil.copyfile(exported, policy)
        else:
            runner.export_policy_to_onnx(str(log_dir), policy.name)
        upload(mlflow.active_run().info.run_id, policy, "policy")
        print(f"[solo-ml] policy exported to {policy}")
    except Exception as err:  # the checkpoints are still there to export later
        print(f"[solo-ml] ONNX export skipped: {err}")
