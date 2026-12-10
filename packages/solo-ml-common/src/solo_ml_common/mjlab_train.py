"""A small mjlab + RSL-RL training loop that logs to MLflow instead of W&B.

It mirrors ``mjlab.scripts.train`` but keeps only what the dummy tasks need: pick a
registered mjlab task, shrink it, train for a few iterations and export the policy.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import mlflow


def train(task_id: str, *, num_envs: int, iterations: int, default_task: str, seed: int = 42) -> None:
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
    agent_cfg.save_interval = max(1, iterations // 2)

    device = "cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "cpu"
    log_dir = Path("logs") / os.environ.get("SOLO_RUN_ID", "local")
    log_dir.mkdir(parents=True, exist_ok=True)

    params = {
        "mjlab_task": task_id,
        "num_envs": num_envs,
        "iterations": iterations,
        "seed": seed,
        "device": device,
    }
    with start_run(default_task, params):
        print(f"[solo-ml] training {task_id} on {device} with {num_envs} envs for {iterations} iterations")
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        runner_cfg = asdict(agent_cfg)
        runner_cfg["logger"] = {"class_name": "solo_ml_common.rsl_rl_mlflow:MlflowLogWriter"}
        runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
        runner = runner_cls(env, runner_cfg, str(log_dir), device)
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)

        try:
            runner.export_policy_to_onnx(str(log_dir), "policy.onnx")
            mlflow.log_artifact(str(log_dir / "policy.onnx"), artifact_path="policy")
        except Exception as err:  # export is a nice-to-have for a dummy task
            print(f"[solo-ml] ONNX export skipped: {err}")
        env.close()
