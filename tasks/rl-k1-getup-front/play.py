"""Watches a checkpoint in mjlab's viewer: ``python play.py Solo-K1-GetUp-Front --checkpoint-file <model_n.pt>``.

Needs a display (MUJOCO_GL unset or "glfw"); ``--viewer viser`` opens it in the browser instead.
"""

import k1_tasks  # noqa: F401  registers the Solo-K1-* tasks
from mjlab.scripts.play import main

if __name__ == "__main__":
    main()
