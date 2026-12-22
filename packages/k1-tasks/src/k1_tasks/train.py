"""The command line of the get-up and kick tasks' train.py, logging to MLflow.

Each task folder's train.py calls :func:`main` with its own defaults. The policy,
``logs/<run id>/policy.onnx``, is also logged to MLflow under ``policy/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from solo_ml_common.mjlab_train import train

import k1_tasks


def main(*, task: str, mjlab_task: str, num_envs: int, iterations: int, description: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    family = [t for t, kind in k1_tasks.TASKS.items() if kind == k1_tasks.TASKS[mjlab_task]]
    parser.add_argument("--mjlab-task", default=mjlab_task, choices=sorted(family))
    parser.add_argument("--iterations", type=int, default=iterations)
    parser.add_argument("--num-envs", type=int, default=num_envs)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="start from scratch even if this run already has checkpoints (after a requeue)",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        help="start from this checkpoint (model_<n>.pt of an earlier run, or "
        "runs:/<MLflow run id>/checkpoints/model_<n>.pt), for training in stages",
    )
    parser.add_argument("--desired-kl", type=float, help="PPO's KL target (B-Human: 0.003 in later stages)")
    parser.add_argument("--std-range", type=float, nargs=2, metavar=("MIN", "MAX"), help="action noise clamp (rad)")
    kick = k1_tasks.TASKS[mjlab_task] == "kick"
    if kick:
        from k1_tasks.kick.stages import DEFAULT_STAGE_ITERATIONS

        parser.add_argument(
            "--stage-iterations",
            type=int,
            nargs=len(DEFAULT_STAGE_ITERATIONS),
            default=DEFAULT_STAGE_ITERATIONS,
            metavar="N",
            help="iterations of stages 0-7 when one run trains them all (default: %(default)s)",
        )
        parser.add_argument(
            "--stage",
            type=int,
            help="train only this stage (0 walking, 1-7 B-Human's, params.py), e.g. with --init-from",
        )
    args = parser.parse_args()

    def configure(env_cfg, agent_cfg) -> None:
        if args.desired_kl is not None:
            agent_cfg.algorithm.desired_kl = args.desired_kl
        if args.std_range is not None:
            agent_cfg.actor.distribution_cfg["std_range"] = tuple(args.std_range)
        if not kick:
            return
        if args.stage is not None:
            from k1_tasks.kick.params import apply_stage

            env_cfg.curriculum.pop("kick_stage", None)
            for name, weight in apply_stage(args.stage).items():
                env_cfg.rewards[name].weight = weight
        else:
            from k1_tasks.kick.stages import stage_starts

            starts = stage_starts(tuple(args.stage_iterations), agent_cfg.num_steps_per_env)
            env_cfg.curriculum["kick_stage"].params["starts"] = starts
            if sum(args.stage_iterations) != args.iterations:
                print(f"[kick] note: stages add up to {sum(args.stage_iterations)} iterations, the run has {args.iterations}")

    train(
        args.mjlab_task,
        num_envs=args.num_envs,
        iterations=args.iterations,
        seed=args.seed,
        save_interval=args.save_interval,
        resume=not args.no_resume,
        init_from=args.init_from,
        configure=configure,
        # The kick's stage schedule starts at stage 0 again after --init-from.
        restart_curricula=kick and args.stage is None,
        extra_params={
            k: v
            for k, v in vars(args).items()
            if k in ("stage", "stage_iterations", "desired_kl", "std_range") and v is not None
        },
        default_task=task,
    )
