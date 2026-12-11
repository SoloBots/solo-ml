"""Dummy RL task: trains mjlab's Mjlab-Cartpole-Balance briefly and logs to MLflow."""

import argparse

from solo_ml_common.mjlab_train import train

TASK = "rl-cartpole-dummy"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mjlab-task", default="Mjlab-Cartpole-Balance")
    args = parser.parse_args()

    train(
        args.mjlab_task,
        num_envs=args.num_envs,
        iterations=args.iterations,
        seed=args.seed,
        default_task=TASK,
    )


if __name__ == "__main__":
    main()
