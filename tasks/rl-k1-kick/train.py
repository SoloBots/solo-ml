"""Trains the Booster K1 to walk to a ball and kick it in a requested direction and range.

Logs to MLflow; the policy, ``logs/<run id>/policy.onnx``, is also logged under ``policy/``.
All options: ``python train.py --help``. The code is in packages/k1-tasks.
"""

from k1_tasks.train import main

if __name__ == "__main__":
    main(
        task="rl-k1-kick",
        mjlab_task="Solo-K1-Kick",
        num_envs=4096,
        iterations=20000,
        description=__doc__,
    )
