"""Booster K1 walking tasks for mjlab.

Importing this package registers:

* ``Solo-K1-Walk-Flat``: velocity commands on flat ground (default)
* ``Solo-K1-Walk-Rough``: the same on up to 10 cm of rough terrain
"""

# mjlab must be imported before booster_mjlab.robots: mjlab loads every installed
# task package (booster_mjlab.tasks among them) on import, and that package imports
# booster_mjlab.robots, which would otherwise still be half initialized.
import mjlab  # first, see above
import mjlab.tasks  # noqa: F401
from booster_mjlab.rl.runner import BoosterOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from k1_walk.env_cfg import k1_walk_flat_env_cfg, k1_walk_rough_env_cfg
from k1_walk.rl_cfg import k1_walk_ppo_runner_cfg

TASKS = {
    "Solo-K1-Walk-Flat": k1_walk_flat_env_cfg,
    "Solo-K1-Walk-Rough": k1_walk_rough_env_cfg,
}

for _task_id, _env_cfg in TASKS.items():
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=_env_cfg(),
        play_env_cfg=_env_cfg(play=True),
        rl_cfg=k1_walk_ppo_runner_cfg(),
        runner_cls=BoosterOnPolicyRunner,
    )
