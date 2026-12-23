"""All kick training stages in one run, on an iteration schedule.

B-Human trains the kick in stages and moves on by hand once the policy kicks well
enough (their README). Here one run goes through stage 0 (walking) and stages 1-7
by iteration count instead: the curriculum term ``kick_stage`` sets the stage's
parameters (params.py) and reward weights whenever the run crosses a boundary, and
the runner takes the stage's KL target (runner.py). The steps are counted by
mjlab's ``common_step_counter``, which checkpoints keep, so a requeued job continues
in the right stage.

The default schedule is a guess, not B-Human's (they give no iteration counts):
check ``Curriculum/kick_stage/stage`` and the kick metrics of the first run and move
the boundaries with ``--stage-iterations``.
"""

from __future__ import annotations

import bisect
from typing import TYPE_CHECKING

import torch

from k1_tasks.kick.params import STAGES, apply_stage

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.curriculum_manager import CurriculumTermCfg

# Iterations per stage, 0-7 (20 000 in all, the task's default run).
DEFAULT_STAGE_ITERATIONS = (1500, 6000, 2000, 2000, 2000, 2000, 3000, 1500)


def stage_starts(iterations_per_stage: tuple[int, ...], steps_per_iteration: int) -> tuple[int, ...]:
    """The env step at which each stage after the first begins."""
    if len(iterations_per_stage) != len(STAGES):
        raise ValueError(f"give iterations for all {len(STAGES)} stages (0-{len(STAGES) - 1})")
    starts, total = [], 0
    for iterations in iterations_per_stage[:-1]:
        total += iterations * steps_per_iteration
        starts.append(total)
    return tuple(starts)


def set_stage(env: ManagerBasedRlEnv, stage: int, base_weights: dict[str, float]) -> None:
    """Applies ``stage``'s parameters and sets every reward weight it changes."""
    weights = {**base_weights, **apply_stage(stage)}
    manager = env.reward_manager
    for name in manager.active_terms:
        if name in weights:
            manager.get_term_cfg(name).weight = weights[name]


class KickStage:
    """Curriculum term ``kick_stage``: the stage for the current step count."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
        self.stage = -1

    def __call__(
        self, env: ManagerBasedRlEnv, env_ids, starts: tuple[int, ...], base_weights: dict[str, float]
    ) -> dict[str, torch.Tensor]:
        # base_weights: stage 1's reward weights (the configuration's); stages change them.
        stage = bisect.bisect_right(starts, env.common_step_counter)
        if stage != self.stage:
            set_stage(env, stage, base_weights)
            if self.stage >= 0:
                print(f"[kick] stage {stage} from step {env.common_step_counter}")
            self.stage = stage
        return {"stage": torch.tensor(float(stage))}
