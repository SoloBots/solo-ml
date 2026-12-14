"""mjlab's velocity PPO runner, plus ONNX metadata play.py needs for this task's actions.

booster_mjlab's runner rewrites the metadata for policies that drive every joint,
which does not fit the 12 leg actions here, so this builds on mjlab's runner.
"""

from __future__ import annotations

from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from k1_walk.env_cfg import LEG_JOINTS
from k1_walk.gait import FREQUENCY_LIMIT, GAIT_FREQUENCY, LEG_ACTION_LIMIT


class WalkRunner(VelocityOnPolicyRunner):
    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        _, _, onnx_path = self._get_export_paths(path)
        if onnx_path.exists():
            attach_metadata_to_onnx(
                str(onnx_path),
                {
                    # The 12 leg actions, in this order, then the step frequency.
                    "action_joint_names": list(LEG_JOINTS),
                    "leg_action_limit": LEG_ACTION_LIMIT,
                    "gait_frequency": GAIT_FREQUENCY,
                    "gait_frequency_limit": FREQUENCY_LIMIT,
                },
            )
