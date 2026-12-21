"""Makes the walking task's code importable: ``k1_walk`` and ``policy_runtime``.

The get-up and kick tasks share the K1 motors, the gait clock and most walk rewards
with ``tasks/rl-k1-walk``. That code stays where it is (the walk is trained from
there); this puts its folder on ``sys.path``. It works because this package is
installed editable from the repository, which ``solo ml run`` uploads whole.
"""

from __future__ import annotations

import sys
from pathlib import Path

WALK_DIR = Path(__file__).resolve().parents[4] / "tasks" / "rl-k1-walk"

if not (WALK_DIR / "k1_walk").is_dir():
    raise ImportError(f"k1_tasks needs the rl-k1-walk task at {WALK_DIR}")
if str(WALK_DIR) not in sys.path:
    sys.path.append(str(WALK_DIR))
