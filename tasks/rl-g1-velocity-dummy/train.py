"""Dummy RL task: trains mjlab's Mjlab-Velocity-Flat-Unitree-G1 briefly and logs to MLflow."""

import argparse

from solo_ml_common.mjlab_train import train

TASK = "rl-g1-velocity-dummy"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mjlab-task", default="Mjlab-Velocity-Flat-Unitree-G1")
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
