"""Watches a trained policy (policy.onnx or model_<n>.pt) in mjlab's viewer.

    uv run python play.py                  # newest logs/*/policy.onnx in this folder
    uv run python play.py path/to/policy.onnx

All options: ``uv run python play.py --help``. The code is in packages/k1-tasks.
"""

from k1_tasks.play import main

if __name__ == "__main__":
    main(mjlab_task="Solo-K1-GetUp-Front")
