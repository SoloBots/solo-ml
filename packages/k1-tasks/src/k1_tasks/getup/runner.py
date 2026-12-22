"""mjlab's PPO runner, exporting ONNX with what a get-up engine on the robot needs."""

from __future__ import annotations

from mjlab.rl.runner import MjlabOnPolicyRunner

from k1_tasks import motors
from k1_tasks.getup.actions import ACTION_LIMIT
from k1_tasks.getup.env_cfg import GAINS, JOINTS

POLICY_INTERFACE = "k1-getup/1"


class GetUpRunner(MjlabOnPolicyRunner):
    export_onnx_on_save = True

    def get_export_metadata(self, run_name: str) -> dict:
        meta = super().get_export_metadata(run_name)
        _, robot = motors.with_gains(GAINS)
        kp, kd = motors.robot_gains(list(JOINTS), robot)
        state = self.env.unwrapped.termination_manager.get_term_cfg("fallen").func
        meta.update(
            {
                "policy_interface": POLICY_INTERFACE,
                # The 22 actions, in this order: target = default + clip(action, +-3).
                "action_joint_names": list(JOINTS),
                "action_limit": ACTION_LIMIT,
                "getup_sides": list(state.sides),
                # Seconds per keyframe at speed 1, per side; progress = elapsed / total.
                "getup_total_time": [float(t) for t in state.motion.total_time.tolist()],
                # PD gains for the real robot (action_joint_names order): the ankles unscaled.
                "robot_joint_stiffness": kp,
                "robot_joint_damping": kd,
            }
        )
        return meta
