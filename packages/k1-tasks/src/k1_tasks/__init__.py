"""Booster K1 get-up and kick tasks for mjlab, after B-Human's IsaacGymRL (Apache-2.0).

Importing this package registers:

* ``Solo-K1-GetUp-Front`` / ``Solo-K1-GetUp-Back``: get up from lying on the front /
  back, guided by B-Human's keyframes (flat ground)
* ``Solo-K1-GetUp``: both sides in one policy, as B-Human trains it
* ``Solo-K1-Kick``: walk to a ball and kick it in a commanded direction and distance
"""

# Order matters: _walk puts rl-k1-walk on sys.path, and mjlab must be imported before
# booster_mjlab.robots (see k1_walk/__init__.py).
from k1_tasks import _walk  # noqa: F401  isort: skip
import mjlab

import mjlab.tasks  # noqa: F401  isort: skip
from mjlab.tasks.registry import register_mjlab_task

from k1_tasks.getup.env_cfg import getup_env_cfg
from k1_tasks.getup.rl_cfg import getup_ppo_runner_cfg
from k1_tasks.getup.runner import GetUpRunner
from k1_tasks.kick.env_cfg import kick_env_cfg
from k1_tasks.kick.rl_cfg import kick_ppo_runner_cfg
from k1_tasks.kick.runner import KickRunner

GETUP_TASKS = {
    "Solo-K1-GetUp-Front": {"sides": ("front",)},
    "Solo-K1-GetUp-Back": {"sides": ("back",)},
    "Solo-K1-GetUp": {"sides": ("front", "back")},
}
KICK_TASKS = {"Solo-K1-Kick": {}}

TASKS = {}
for _task_id, _kwargs in GETUP_TASKS.items():
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=getup_env_cfg(**_kwargs),
        play_env_cfg=getup_env_cfg(play=True, **_kwargs),
        rl_cfg=getup_ppo_runner_cfg(),
        runner_cls=GetUpRunner,
    )
    TASKS[_task_id] = "getup"
for _task_id in KICK_TASKS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=kick_env_cfg(),
        play_env_cfg=kick_env_cfg(play=True),
        rl_cfg=kick_ppo_runner_cfg(),
        runner_cls=KickRunner,
    )
    TASKS[_task_id] = "kick"
