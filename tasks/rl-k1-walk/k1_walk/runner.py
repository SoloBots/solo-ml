"""mjlab's velocity PPO runner, plus ONNX metadata play.py needs for this task's actions.

booster_mjlab's runner rewrites the metadata for policies that drive every joint,
which does not fit the 12 leg actions here, so this builds on mjlab's runner.
"""

from __future__ import annotations

import mlflow
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from policy_runtime import POLICY_INTERFACE
from solo_ml_common.models import register_checkpoint

from k1_walk.env_cfg import LEG_JOINTS
from k1_walk.gait import FREQUENCY_LIMIT, GAIT_FREQUENCY, LEG_ACTION_LIMIT
from k1_walk.motors import robot_gains


def walk_metadata(base: dict) -> dict:
    """What play.py and policy_runtime.py need on top of mjlab's own metadata ``base``."""
    robot_kp, robot_kd = robot_gains(base["joint_names"], base["joint_stiffness"], base["joint_damping"])
    return {
        # Which policy_runtime.py can run this policy (and the simulator / robot).
        "policy_interface": POLICY_INTERFACE,
        # The 12 leg actions, in this order, then the step frequency.
        "action_joint_names": list(LEG_JOINTS),
        "leg_action_limit": LEG_ACTION_LIMIT,
        "gait_frequency": GAIT_FREQUENCY,
        "gait_frequency_limit": FREQUENCY_LIMIT,
        # PD gains for the real robot (joint_names order). joint_stiffness and
        # joint_damping are the simulation's: its ankles are scaled (motors.py).
        "robot_joint_stiffness": robot_kp,
        "robot_joint_damping": robot_kd,
    }


class WalkRunner(VelocityOnPolicyRunner):
    _exported = False
    _registered = -1

    def get_export_metadata(self, run_name: str) -> dict:
        base = super().get_export_metadata(run_name)
        return base | walk_metadata(base)

    def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx", verbose: bool = False) -> None:
        super().export_policy_to_onnx(path, filename, verbose)
        self._exported = True

    def save(self, path: str, infos=None) -> None:
        self._exported = False
        super().save(path, infos)
        # mjlab only prints a failed export. The file is then still the previous checkpoint's.
        if self._exported:
            self._register(str(self._get_export_paths(path)[2]))

    def _register(self, onnx_path: str) -> None:
        """Lists the checkpoint as a model in MLflow, for tasks/rl-k1-walk-test."""
        run, iteration = mlflow.active_run(), self.current_learning_iteration
        # RSL-RL saves the last iteration twice if it is also a multiple of the interval.
        if run is None or iteration == self._registered:
            return
        try:
            register_checkpoint(run, onnx_path, iteration)
            self._registered = iteration
        except Exception as err:  # never worth stopping the training for; the test catches up
            print(f"[solo-ml] checkpoint {iteration} is not registered as a model: {err}")
