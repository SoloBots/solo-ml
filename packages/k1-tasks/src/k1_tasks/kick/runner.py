"""mjlab's PPO runner, exporting ONNX with what a kick engine on the robot needs."""

from __future__ import annotations

from k1_walk.env_cfg import LEG_JOINTS
from k1_walk.gait import FREQUENCY_LIMIT, GAIT_FREQUENCY, LEG_ACTION_LIMIT
from k1_walk.motors import robot_gains
from mjlab.rl.runner import MjlabOnPolicyRunner

from k1_tasks.kick import ball as ball_model
from k1_tasks.kick.params import KICK
from k1_tasks.kick.state import FEET_EDGES, SOLE_Z

POLICY_INTERFACE = "k1-kick/1"


class KickRunner(MjlabOnPolicyRunner):
    export_onnx_on_save = True

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        super().__init__(env, train_cfg, log_dir, device)
        # The KL target of the current stage (params.py), if it has one, before each update.
        default_kl = self.alg.desired_kl
        update = self.alg.update

        def update_with_stage_kl(*args, **kwargs):
            self.alg.desired_kl = KICK.desired_kl if KICK.desired_kl is not None else default_kl
            return update(*args, **kwargs)

        self.alg.update = update_with_stage_kl

    def get_export_metadata(self, run_name: str) -> dict:
        meta = super().get_export_metadata(run_name)
        kp, kd = robot_gains(
            meta["joint_names"].split(",") if isinstance(meta["joint_names"], str) else list(meta["joint_names"]),
            [float(x) for x in _values(meta["joint_stiffness"])],
            [float(x) for x in _values(meta["joint_damping"])],
        )
        meta.update(
            {
                "policy_interface": POLICY_INTERFACE,
                # 0: a walk with the command in the ball's slots (stage 0), else the kick.
                "kick_stage": KICK.stage,
                # The 12 leg actions, in this order, then the step frequency (as the walk).
                "action_joint_names": list(LEG_JOINTS),
                "leg_action_limit": LEG_ACTION_LIMIT,
                "gait_frequency": GAIT_FREQUENCY,
                "gait_frequency_limit": FREQUENCY_LIMIT,
                # The ball is seen relative to the midpoint of the soles (x forward, y left).
                "ball_radius": ball_model.RADIUS,
                "ball_friction": ball_model.BALL_FRICTION,
                "sole_z": SOLE_Z,
                "feet_edges": [v for edge in FEET_EDGES for v in edge],
                "robot_joint_stiffness": kp,
                "robot_joint_damping": kd,
            }
        )
        return meta


def _values(x):
    return x.split(",") if isinstance(x, str) else list(x)
