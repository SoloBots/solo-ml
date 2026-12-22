"""PPO settings, following B-Human's K1 kick (K1_Ball.yaml) where RSL-RL allows it.

Discount 0.98, GAE lambda 0.95, 24 steps per env per iteration, 20 passes over the
whole batch, clip 0.2, adaptive learning rate aiming at a KL of 0.01 (B-Human: 0.003
from stage 6 on, set by the stage schedule). B-Human keeps the entropy between -11 and
-10 (13 actions: an action noise of ~0.11 rad, later -16.5..-16: ~0.075 rad); here
the noise is clamped to 0.1-0.2 rad like the walk. Networks as the walk's. No
symmetry (B-Human's kick runner has none, and kick requests are not mirrored).
"""

from __future__ import annotations

from booster_mjlab.rl.config import RslRlOnPolicyRunnerCfg
from booster_mjlab.tasks.velocity.config.k1.rl_cfg import booster_k1_ppo_runner_cfg


def kick_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = booster_k1_ppo_runner_cfg(optimizer="adam")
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
    algorithm.clip_param = 0.2
    algorithm.num_learning_epochs = 20
    algorithm.num_mini_batches = 1
    algorithm.desired_kl = 0.01
    algorithm.schedule = "adaptive"
    algorithm.entropy_coef = 0.0
    algorithm.symmetry_cfg = None
    cfg.num_steps_per_env = 24
    cfg.experiment_name = "k1_kick"
    cfg.save_interval = 100
    cfg.max_iterations = 20_000
    return cfg
