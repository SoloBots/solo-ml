"""PPO settings, following B-Human's K1 stand-up (K1_Stand_Up.yaml) where RSL-RL allows it.

Discount 0.98, GAE lambda 0.95, 24 steps per env per iteration, 20 passes over the
whole batch, clip 0.1, an adaptive learning rate aiming at a KL of 0.01. B-Human
keeps the policy's entropy between -11 and -10, which for 22 actions is an action
noise of about 0.15 rad; here the noise starts at 0.15 and is clamped to
0.14-0.16. Networks: actor 256-128-128, critic 256-256-128, ELU. No symmetry
loss (B-Human's is switched off for the stand-up).

B-Human trains the first 10-20k iterations with 1024 robots, then fine-tunes a
policy that can stand up with more robots and a smaller KL target (0.003):
``train.py --init-from <checkpoint> --num-envs 4096 --desired-kl 0.003``.
"""

from __future__ import annotations

from booster_mjlab.rl.config import RslRlOnPolicyRunnerCfg
from booster_mjlab.tasks.velocity.config.k1.rl_cfg import booster_k1_ppo_runner_cfg

INIT_STD = 0.15
STD_RANGE = (0.14, 0.16)


def getup_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = booster_k1_ppo_runner_cfg(optimizer="adam")
    cfg.actor.hidden_dims = (256, 128, 128)
    cfg.critic.hidden_dims = (256, 256, 128)
    cfg.actor.distribution_cfg = {
        "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
        "init_std": INIT_STD,
        "std_type": "log",
        "std_range": STD_RANGE,
    }
    algorithm = cfg.algorithm
    algorithm.gamma = 0.98
    algorithm.lam = 0.95
    algorithm.clip_param = 0.1
    algorithm.num_learning_epochs = 20
    algorithm.num_mini_batches = 1
    algorithm.learning_rate = 1.0e-3
    algorithm.desired_kl = 0.01
    algorithm.schedule = "adaptive"
    algorithm.entropy_coef = 0.0
    algorithm.symmetry_cfg = None
    cfg.num_steps_per_env = 24
    cfg.experiment_name = "k1_getup"
    cfg.save_interval = 100
    cfg.max_iterations = 10_000
    return cfg
