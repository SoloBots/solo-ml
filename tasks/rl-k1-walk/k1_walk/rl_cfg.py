"""PPO settings, following B-Human's K1 walk where RSL-RL allows it.

From B-Human's K1.yaml: discount 0.98, GAE lambda 0.95, 24 steps per env per
iteration, 20 passes over the whole batch, an adaptive learning rate aiming at a
KL of 0.01, and a starting action noise of exp(-2) = 0.135 rad. B-Human then keeps
the noise in a narrow band through an entropy target; here it is clamped to
0.1-0.2 rad. Their networks: actor 256-128-128, critic 256-256-128, ELU.

Left/right mirroring: every transition is also trained on in its mirrored form
(symmetry.py). B-Human mirrors the same way for a symmetry loss.
"""

from __future__ import annotations

from booster_mjlab.rl.config import RslRlOnPolicyRunnerCfg
from booster_mjlab.tasks.velocity.config.k1.rl_cfg import booster_k1_symmetric_ppo_runner_cfg


def k1_walk_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = booster_k1_symmetric_ppo_runner_cfg(optimizer="adam")
    cfg.actor.hidden_dims = (256, 128, 128)
    cfg.critic.hidden_dims = (256, 256, 128)
    cfg.actor.distribution_cfg = {
        "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
        "init_std": 0.135,
        "std_type": "log",
        "std_range": (0.1, 0.2),
    }
    algorithm = cfg.algorithm
    algorithm.gamma = 0.98
    algorithm.lam = 0.95
    algorithm.num_learning_epochs = 20
    algorithm.num_mini_batches = 1
    algorithm.desired_kl = 0.01
    algorithm.schedule = "adaptive"
    algorithm.entropy_coef = 0.0
    algorithm.symmetry_cfg.data_augmentation_func = "k1_walk.symmetry:augment_symmetries"
    cfg.num_steps_per_env = 24
    cfg.experiment_name = "k1_walk"
    cfg.save_interval = 250
    cfg.max_iterations = 20_000
    return cfg
