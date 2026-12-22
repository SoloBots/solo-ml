"""Trains the Booster K1 to get up from lying on its front, following B-Human's keyframes.

Logs to MLflow; the policy, ``logs/<run id>/policy.onnx``, is also logged under ``policy/``.
All options: ``python train.py --help``. The code is in packages/k1-tasks.
"""

from k1_tasks.train import main

if __name__ == "__main__":
    main(
        task="rl-k1-getup-front",
        mjlab_task="Solo-K1-GetUp-Front",
        num_envs=1024,
        iterations=10000,
        description=__doc__,
    )
