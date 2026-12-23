"""Watches a get-up or kick policy in mjlab's viewer, in the same environment it trained in.

Each task folder's play.py calls :func:`main` with its own mjlab task, so no task name
is needed. The policy can be the exported ``policy.onnx`` (also the one in MLflow under
``policy/``) or a checkpoint ``model_<n>.pt``:

    uv run python play.py                       # newest logs/*/policy.onnx in this folder
    uv run python play.py path/to/policy.onnx
    uv run python play.py logs/<run>/model_9999.pt
    uv run python play.py --num-envs 4 --viewer viser

The native viewer needs a display; without one (or with ``--viewer viser``) it opens in
the browser. On macOS the native viewer needs ``uv run mjpython play.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import k1_tasks


def _newest_policy() -> Path | None:
    found = sorted(Path("logs").glob("*/policy.onnx"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def _kick_stage(path: Path) -> int:
    """``kick_stage`` from policy.onnx's metadata; 1 for checkpoints and older exports."""
    if path.suffix != ".onnx":
        return 1
    import onnxruntime as ort

    meta = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).get_modelmeta()
    return int(float(meta.custom_metadata_map.get("kick_stage", 1)))


class OnnxPolicy:
    """Runs ``policy.onnx`` (observation normalizer included) on the actor observations."""

    def __init__(self, path: Path, device: str) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.device = device
        meta = self.session.get_modelmeta().custom_metadata_map
        self.interface = meta.get("policy_interface", "?")

    def __call__(self, obs) -> torch.Tensor:
        actor = obs["actor"] if not isinstance(obs, torch.Tensor) else obs
        x = actor.detach().cpu().numpy().astype(np.float32)
        # The export has a batch of 1, so run the robots one by one.
        out = [self.session.run(None, {self.input.name: row[None]})[0][0] for row in x]
        return torch.from_numpy(np.stack(out)).to(self.device)


def main(*, mjlab_task: str) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("policy", nargs="?", type=Path, help="policy.onnx or model_<n>.pt (default: newest logs/*/policy.onnx)")
    family = [t for t, kind in k1_tasks.TASKS.items() if kind == k1_tasks.TASKS[mjlab_task]]
    parser.add_argument("--mjlab-task", default=mjlab_task, choices=sorted(family))
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--viewer", choices=("auto", "native", "viser"), default="auto")
    parser.add_argument("--device", help="default: cuda:0 if available, else cpu")
    args = parser.parse_args()

    path = args.policy or _newest_policy()
    if path is None:
        sys.exit("no policy given and no logs/*/policy.onnx here: pass policy.onnx or model_<n>.pt")
    if not path.is_file():
        sys.exit(f"{path} does not exist")

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if k1_tasks.TASKS[args.mjlab_task] == "kick":
        # The stage the policy was trained in (a stage 0 policy walks from commands).
        stage = _kick_stage(path)
        from k1_tasks.kick.params import apply_stage

        apply_stage(stage)
        print(f"[play] kick stage {stage}" + (" (walking from velocity commands)" if stage == 0 else ""))
    env_cfg = load_env_cfg(args.mjlab_task, play=True)
    agent_cfg = load_rl_cfg(args.mjlab_task)
    env_cfg.scene.num_envs = args.num_envs
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device), clip_actions=agent_cfg.clip_actions)

    if path.suffix == ".onnx":
        policy = OnnxPolicy(path, device)
        print(f"[play] {args.mjlab_task}: {path} ({policy.interface})")
    else:
        runner_cls = load_runner_cls(args.mjlab_task) or MjlabOnPolicyRunner
        runner = runner_cls(env, asdict(agent_cfg), device=device)
        runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)
        print(f"[play] {args.mjlab_task}: {path}")

    viewer = args.viewer
    if viewer == "auto":
        viewer = "native" if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) else "viser"
    if viewer == "native":
        NativeMujocoViewer(env, policy).run()
    else:
        ViserPlayViewer(env, policy).run()
    env.close()
