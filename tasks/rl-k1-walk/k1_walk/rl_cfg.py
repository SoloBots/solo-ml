"""PPO settings: booster_mjlab's K1 velocity PPO with left/right mirror augmentation.

Mirroring is not a style prior: every transition is also trained on in its mirrored
form, which gives a symmetric gait and needs fewer samples. B-Human uses a symmetry
loss for the same reason (``symmetry_coef``).
"""

from __future__ import annotations

from booster_mjlab.rl.config import RslRlOnPolicyRunnerCfg
from booster_mjlab.tasks.velocity.config.k1.rl_cfg import booster_k1_symmetric_ppo_runner_cfg


def k1_walk_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = booster_k1_symmetric_ppo_runner_cfg(optimizer="adam")
    # booster_mjlab's mirroring does not know the gait clock observation.
    cfg.algorithm.symmetry_cfg.data_augmentation_func = "k1_walk.symmetry:augment_symmetries"
    cfg.experiment_name = "k1_walk"
    cfg.save_interval = 250
    cfg.max_iterations = 10_000
    return cfg
