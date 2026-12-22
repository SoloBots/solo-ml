"""Trains a velocity-command walking policy for the Booster K1 and logs it to MLflow.

Training starts on flat ground (``--flat-iterations``) and continues on rough terrain that
gets harder for each robot as it copes (k1_walk/terrain.py), all in one run.

The policy, ``logs/<run id>/policy.onnx``, is also logged to MLflow under ``policy/``.
Watch it walk with ``play.py``.
"""

import argparse
from pathlib import Path

import k1_walk
from solo_ml_common.mjlab_train import train

TASK = "rl-k1-walk"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjlab-task", default="Solo-K1-Walk-Rough", choices=sorted(k1_walk.TASKS))
    parser.add_argument("--iterations", type=int, default=10_000, help="in total, both stages together")
    parser.add_argument(
        "--flat-iterations",
        type=int,
        default=5_000,
        help="how many of them are on flat ground before the rough terrain (Solo-K1-Walk-Rough only)",
    )
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--save-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="start from scratch even if this run already has checkpoints (after a requeue)",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        help="start from this checkpoint (model_<n>.pt of an earlier run); the iterations it was "
        "trained for count towards --flat-iterations",
    )
    args = parser.parse_args()
    rough = args.mjlab_task == "Solo-K1-Walk-Rough"

    def configure(env_cfg, agent_cfg) -> None:
        if rough:
            env_cfg.curriculum["terrain"].params["flat_steps"] = args.flat_iterations * agent_cfg.num_steps_per_env

    train(
        args.mjlab_task,
        num_envs=args.num_envs,
        iterations=args.iterations,
        seed=args.seed,
        save_interval=args.save_interval,
        resume=not args.no_resume,
        init_from=args.init_from,
        configure=configure,
        extra_params={"flat_iterations": args.flat_iterations} if rough else None,
        default_task=TASK,
    )


if __name__ == "__main__":
    main()
