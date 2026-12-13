"""Trains a velocity-command walking policy for the Booster K1 and logs it to MLflow.

The policy, ``logs/<run id>/policy.onnx``, is also logged to MLflow under ``policy/``.
Watch it walk with ``play.py``.
"""

import argparse

import k1_walk
from solo_ml_common.mjlab_train import train

TASK = "rl-k1-walk"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjlab-task", default="Solo-K1-Walk-Flat", choices=sorted(k1_walk.TASKS))
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--save-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="start from scratch even if this run already has checkpoints (after a requeue)",
    )
    args = parser.parse_args()

    train(
        args.mjlab_task,
        num_envs=args.num_envs,
        iterations=args.iterations,
        seed=args.seed,
        save_interval=args.save_interval,
        resume=not args.no_resume,
        default_task=TASK,
    )


if __name__ == "__main__":
    main()
