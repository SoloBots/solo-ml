"""The K1 walking policy outside of mjlab: ONNX model, observations, actions, gait clock.

Needs only numpy and onnxruntime, so it runs on the robot as well. ``play.py`` (plain
MuJoCo) and ``robot/deploy.py`` (the real K1) both use it, so the policy sees exactly
the same observations in both places. It mirrors what training does in mjlab
(``k1_walk/gait.py`` and the actor observations in ``k1_walk/env_cfg.py``):

* Legs: target = default + clip(action, +-2) rad, then clipped to the joint limits.
* Step frequency: 1.5 Hz + clip(action, +-0.5), or 0 when the command is all zero
  (standing), which stops the gait clock.
* The gait phase moves on right after the policy acts.
* A fresh observation history is filled with the first value, as mjlab does.
"""

from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

# What a policy.onnx must look like for this runtime: observation terms, actions, gait
# clock. Training writes it into the ONNX metadata (k1_walk/runner.py). Change the
# number whenever the observations or actions change in a way this file has to follow,
# so an old runtime refuses a new policy instead of walking badly.
POLICY_INTERFACE = "k1-walk/1"

# The observation terms Walker.term can build.
KNOWN_TERMS = {"base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command", "gait"}

# One policy step: MuJoCo timestep 0.005 s x decimation 4 in training (50 Hz).
# play.py checks this against the training config.
STEP_DT = 0.02

# Leg joint limits (rad) of booster_mjlab's K1 model (k1.xml), which training clips
# the leg targets to. play.py checks them against the model.
K1_LEG_LIMITS = {
    "Left_Hip_Pitch": (-3.0, 2.21),
    "Left_Hip_Roll": (-0.38, 1.57),
    "Left_Hip_Yaw": (-1.0, 1.0),
    "Left_Knee_Pitch": (0.0, 2.35),
    "Left_Ankle_Pitch": (-0.87, 0.345),
    "Left_Ankle_Roll": (-0.345, 0.345),
    "Right_Hip_Pitch": (-3.0, 2.21),
    "Right_Hip_Roll": (-1.57, 0.38),
    "Right_Hip_Yaw": (-1.0, 1.0),
    "Right_Knee_Pitch": (0.0, 2.35),
    "Right_Ankle_Pitch": (-0.87, 0.345),
    "Right_Ankle_Roll": (-0.345, 0.345),
}


def _csv(text: str) -> list[str]:
    return [item for item in text.split(",") if item]


def _floats(text: str) -> np.ndarray:
    return np.array([float(item) for item in _csv(text)])


class Policy:
    """The ONNX policy plus what its metadata says about how to feed and read it."""

    def __init__(self, path: str, threads: int | None = None) -> None:
        # threads: onnxruntime's intra-op threads (None = its default, one per core).
        # A batch of one is tiny, so 1 is usually fastest when other processes need CPU.
        options = ort.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        missing = {
            "joint_names",
            "default_joint_pos",
            "action_scale",
            "observation_names",
            "action_joint_names",
            "gait_frequency",
        } - meta.keys()
        if missing:
            sys.exit(
                f"{path} has no {', '.join(sorted(missing))} metadata. Use the policy.onnx "
                "that train.py writes, not a bare export. Policies trained before the B-Human "
                "action layout (13 actions) need the play.py of their own commit."
            )
        # Policies exported before the key existed (13-action layout) carry none and are
        # checked by their observation terms and action count only.
        self.interface = meta.get("policy_interface")
        if self.interface is not None and self.interface != POLICY_INTERFACE:
            sys.exit(
                f"{path} needs policy interface {self.interface}, this policy_runtime.py speaks "
                f"{POLICY_INTERFACE}. Use the policy_runtime.py of the commit that trained it."
            )
        self.input_name = self.session.get_inputs()[0].name
        self.joint_names = _csv(meta["joint_names"])
        self.default_joint_pos = _floats(meta["default_joint_pos"])
        n_joints = len(self.joint_names)
        # PD gains of every joint, in joint_names order, as training used them.
        self.joint_stiffness = _floats(meta["joint_stiffness"]) if "joint_stiffness" in meta else None
        self.joint_damping = _floats(meta["joint_damping"]) if "joint_damping" in meta else None
        # PD gains for the real robot. Training scales the ankles' damping (k1_walk/motors.py),
        # the robot gets the unscaled values. Older policies have none: there the
        # simulation's gains are the robot's.
        robot_kp, robot_kd = meta.get("robot_joint_stiffness"), meta.get("robot_joint_damping")
        self.robot_joint_stiffness = _floats(robot_kp) if robot_kp else self.joint_stiffness
        self.robot_joint_damping = _floats(robot_kd) if robot_kd else self.joint_damping
        for gains in (self.joint_stiffness, self.joint_damping, self.robot_joint_stiffness, self.robot_joint_damping):
            if gains is not None and len(gains) != n_joints:
                sys.exit(f"{path}: {len(gains)} PD gains for {n_joints} joints")
        self.action_scale = _floats(meta["action_scale"])
        self.leg_names = _csv(meta["action_joint_names"])
        index = {name: i for i, name in enumerate(self.joint_names)}
        self.leg_index = np.array([index[name] for name in self.leg_names])
        self.leg_default = self.default_joint_pos[self.leg_index]
        self.held_names = [name for name in self.joint_names if name not in self.leg_names]
        self.held_default = self.default_joint_pos[[index[name] for name in self.held_names]]
        self.leg_action_limit = float(meta.get("leg_action_limit", "2.0"))
        self.gait_frequency = float(meta["gait_frequency"])
        self.gait_frequency_limit = float(meta.get("gait_frequency_limit", "0.5"))
        self.terms = _csv(meta["observation_names"])
        n = len(self.terms)
        self.scales = _floats(meta.get("observation_terms_scale", ",".join(["1"] * n)))
        self.history = [int(h) for h in _floats(meta.get("observation_terms_history_length", ",".join(["0"] * n)))]
        clips = meta.get("observation_terms_clip", ",".join(["-inf;inf"] * n))
        self.clips = [tuple(float(v) for v in clip.split(";")) for clip in clips.split(",")]
        self.obs_size = self.session.get_inputs()[0].shape[-1]
        unknown = [term for term in self.terms if term not in KNOWN_TERMS]
        if unknown:
            sys.exit(f"{path} observes {', '.join(unknown)}, which policy_runtime.py cannot build")
        n_actions = self.session.get_outputs()[0].shape[-1]
        if isinstance(n_actions, int) and n_actions != len(self.leg_names) + 1:
            sys.exit(
                f"{path} has {n_actions} actions, policy_runtime.py expects {len(self.leg_names)} legs "
                "+ step frequency. Use the play.py of the commit that trained it."
            )

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: obs[None].astype(np.float32)})
        return out[0][0].astype(np.float64)


@dataclass
class Sensors:
    """What the policy needs from the robot, legs in ``Policy.leg_names`` order."""

    gyro: np.ndarray  # IMU angular velocity in the trunk frame, rad/s
    projected_gravity: np.ndarray  # unit gravity direction in the trunk frame
    leg_pos: np.ndarray  # absolute joint angles, rad
    leg_vel: np.ndarray  # joint speeds, rad/s


def projected_gravity_from_quat(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Gravity (0, 0, -1) in the body frame of a world-from-body quaternion."""
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return rot.T @ np.array([0.0, 0.0, -1.0])


def projected_gravity_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Gravity (0, 0, -1) in the body frame for Z-Y-X Euler angles (Booster's IMU rpy).

    Same as booster_gym's deploy (``rotate_vector_inverse_rpy``). Yaw drops out.
    """
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    return np.array([sp, -sr * cp, -cr * cp])


class Walker:
    """Builds observations the way mjlab does and turns actions into leg targets."""

    def __init__(self, policy: Policy, leg_limits: np.ndarray | None = None, step_dt: float = STEP_DT) -> None:
        self.policy = policy
        self.step_dt = step_dt
        if leg_limits is None:
            leg_limits = np.array([K1_LEG_LIMITS[name] for name in policy.leg_names])
        self.leg_limits = np.asarray(leg_limits, dtype=float)
        self.reset()

    def reset(self) -> None:
        self.last_action = np.zeros(len(self.policy.leg_names) + 1)  # clipped, as the robot used it
        self.phase = 0.0
        self.frequency = 0.0
        self.buffers = [deque(maxlen=h) if h > 0 else None for h in self.policy.history]
        self.last_obs: np.ndarray | None = None
        self.last_raw_action: np.ndarray | None = None

    @staticmethod
    def standing(command: np.ndarray) -> bool:
        return bool(np.all(np.asarray(command) == 0.0))

    def term(self, name: str, sensors: Sensors, command: np.ndarray) -> np.ndarray:
        if name == "base_ang_vel":
            return np.asarray(sensors.gyro, dtype=float)
        if name == "projected_gravity":
            return np.asarray(sensors.projected_gravity, dtype=float)
        if name == "joint_pos":
            return np.asarray(sensors.leg_pos, dtype=float) - self.policy.leg_default
        if name == "joint_vel":
            return np.asarray(sensors.leg_vel, dtype=float)
        if name == "actions":
            return self.last_action.copy()
        if name == "command":
            return np.asarray(command, dtype=float)
        if name == "gait":
            if self.frequency <= 1.0e-8:
                return np.zeros(2)
            angle = 2.0 * np.pi * self.phase
            return np.array([np.cos(angle), np.sin(angle)])
        raise KeyError(f"policy_runtime does not know the observation term '{name}', add it to Walker.term")

    def observation(self, sensors: Sensors, command: np.ndarray) -> np.ndarray:
        p = self.policy
        parts = []
        for i, name in enumerate(p.terms):
            value = np.clip(self.term(name, sensors, command) * p.scales[i], *p.clips[i])
            buffer = self.buffers[i]
            if buffer is None:
                parts.append(value)
                continue
            if not buffer:  # mjlab fills a fresh history with the first value
                buffer.extend([value] * buffer.maxlen)
            buffer.append(value)
            parts.append(np.concatenate(buffer))
        obs = np.concatenate(parts)
        if obs.shape[0] != p.obs_size:
            raise ValueError(f"built {obs.shape[0]} observations, the policy wants {p.obs_size}")
        return obs

    def act(self, action: np.ndarray, command: np.ndarray) -> np.ndarray:
        """Leg joint targets (rad, leg order) for a raw policy output; moves the gait clock on."""
        p = self.policy
        legs = np.clip(action[:-1], -p.leg_action_limit, p.leg_action_limit)
        offset = float(np.clip(action[-1], -p.gait_frequency_limit, p.gait_frequency_limit))
        self.last_action = np.append(legs, offset)
        targets = np.clip(p.leg_default + p.action_scale * legs, self.leg_limits[:, 0], self.leg_limits[:, 1])
        # The gait clock moves on right after the policy acts, as in k1_walk.gait.GaitAction.
        self.frequency = 0.0 if self.standing(command) else p.gait_frequency + offset
        self.phase = (self.phase + self.step_dt * self.frequency) % 1.0
        return targets

    def step(self, sensors: Sensors, command: np.ndarray) -> np.ndarray:
        """One policy step: observation, inference, leg targets."""
        command = np.asarray(command, dtype=float)
        self.last_obs = self.observation(sensors, command)
        self.last_raw_action = self.policy(self.last_obs)
        return self.act(self.last_raw_action, command)
