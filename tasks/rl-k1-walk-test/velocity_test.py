"""How well a K1 walking policy follows velocity commands in plain MuJoCo.

A test is a fixed list of episodes: every command below, on flat and on rough ground, once
per seed. The seed decides the robot's start pose, the sensor noise (as strong as in
training) and the random commands of "changes", so all policies get the same episodes.

An episode starts from standing. Its velocity is the average over one second, which hides
the swaying of single steps, in the robot's heading frame. It is compared with the command
from 1.5 s after each command change on.

``score`` is 0 to 100: 100 means exactly the commanded velocity all the time. An error of
0.25 m/s, or 0.5 rad/s, brings the speed or the turning half of it down to 37 %. The time
after a fall counts as 0. Every kind of command counts the same, and both grounds do.
"""

from __future__ import annotations

import contextlib
import functools
import io
import sys
from pathlib import Path

WALK_DIR = Path(__file__).resolve().parents[1] / "rl-k1-walk"
if str(WALK_DIR) not in sys.path:
    sys.path.append(str(WALK_DIR))

import numpy as np  # noqa: E402
from play import K1, Command, Controller  # noqa: E402
from policy_runtime import Policy, Sensors  # noqa: E402

TERRAINS = {"flat": "Solo-K1-Walk-Flat", "rough": "Solo-K1-Walk-Rough"}
# vx, vy (m/s), wz (rad/s). Training samples x -1..2, y -1..1, turn -1.5..1.5.
COMMANDS: dict[str, list[tuple[float, float, float]] | None] = {
    "stand": [(0.0, 0.0, 0.0)],
    "slow": [(0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.2)],
    "forward": [(0.5, 0.0, 0.0), (1.0, 0.0, 0.0)],
    "fast": [(1.5, 0.0, 0.0), (2.0, 0.0, 0.0)],
    "backward": [(-0.5, 0.0, 0.0), (-1.0, 0.0, 0.0)],
    "sideways": [(0.0, 0.5, 0.0), (0.0, -0.5, 0.0)],
    "turn": [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)],
    "mixed": [(0.5, 0.3, 0.5), (1.0, -0.3, -0.5)],
    "changes": None,  # random commands, a new one every CHANGE_S; the last one also gets the rest
}
EPISODE_S = 10.0
CHANGE_S = 3.0
CHANGE_LOW, CHANGE_HIGH = np.array([-0.5, -0.5, -1.0]), np.array([1.0, 0.5, 1.0])

SETTLE_S = 1.5  # after a new command, before it is compared
WINDOW_S = 1.0  # velocities are averaged over this
SPEED_TOLERANCE, TURN_TOLERANCE = 0.25, 0.5  # m/s, rad/s
FALLEN_HEIGHT = 0.25  # trunk, m; it is at 0.5 when standing

TERRAIN_SEED = 0
START_RADIUS = 3.0
# Standard deviations of the sensor noise in training (k1_walk/env_cfg.py).
NOISE_GRAVITY, NOISE_GYRO, NOISE_LEG_POS, NOISE_LEG_VEL = 0.01, 0.1, 0.01, 0.5


class NoisyController(Controller):
    rng: np.random.Generator

    def sensors(self) -> Sensors:
        clean, normal = super().sensors(), self.rng.normal
        return Sensors(
            gyro=clean.gyro + normal(0.0, NOISE_GYRO, 3),
            projected_gravity=clean.projected_gravity + normal(0.0, NOISE_GRAVITY, 3),
            leg_pos=clean.leg_pos + normal(0.0, NOISE_LEG_POS, len(clean.leg_pos)),
            leg_vel=clean.leg_vel + normal(0.0, NOISE_LEG_VEL, len(clean.leg_vel)),
        )


@functools.cache
def _robot(terrain: str) -> K1:
    return K1(TERRAINS[terrain], terrain_seed=TERRAIN_SEED)


def _place(k1: K1, rng: np.random.Generator) -> None:
    """Standing at a random spot near the middle, with a random heading."""
    k1.reset()
    x, y = rng.uniform(-START_RADIUS, START_RADIUS, 2)
    yaw = rng.uniform(-np.pi, np.pi)
    k1.data.qpos[:2] += (x, y)
    k1.data.qpos[3:7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))


def _heading_velocity(k1: K1, trunk: int) -> tuple[float, float, float]:
    """vx, vy in the heading frame and the turn rate about the vertical axis."""
    rot = k1.data.xmat[trunk].reshape(3, 3)
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
    x, y = k1.data.qvel[:2]
    # A free joint's angular velocity is in the body frame.
    return x * np.cos(yaw) + y * np.sin(yaw), y * np.cos(yaw) - x * np.sin(yaw), rot[2] @ k1.data.qvel[3:6]


def run_episode(k1: K1, controller: NoisyController, commands: np.ndarray, rng: np.random.Generator) -> dict:
    """Walks through ``commands`` (one row per policy step) and compares."""
    _place(k1, rng)
    controller.rng = rng
    controller.reset()
    steps, dt = len(commands), k1.model.opt.timestep * k1.decimation
    velocity = np.zeros((steps, 3))
    fell_at = None
    for i, command in enumerate(commands):
        controller.command.value = command
        controller.step()
        if k1.data.qpos[2] < FALLEN_HEIGHT or not np.isfinite(k1.data.qpos).all():
            fell_at = i
            break
        velocity[i] = _heading_velocity(k1, controller.trunk)
    return {"fell_at_s": None if fell_at is None else fell_at * dt, **compare(commands, velocity, fell_at, dt)}


def compare(commands: np.ndarray, velocity: np.ndarray, fell_at: int | None, dt: float) -> dict:
    """Score and mean absolute errors of one episode; the errors only cover the time before a fall."""
    steps, half, settle = len(commands), round(WINDOW_S / 2 / dt), round(SETTLE_S / dt)
    # Steps whose window lies in one command, after settling.
    changes = [0, *(np.flatnonzero(np.any(np.diff(commands, axis=0) != 0, axis=1)) + 1), steps]
    compared = np.concatenate([np.arange(a + settle, b - half) for a, b in zip(changes, changes[1:])])
    end = steps if fell_at is None else fell_at
    walked = compared[compared + half < end]
    total = np.vstack([np.zeros(3), np.cumsum(velocity, axis=0)])
    average = (total[walked + half + 1] - total[walked - half]) / (2 * half + 1)
    error = average - commands[walked]
    speed_error = np.hypot(error[:, 0], error[:, 1])
    quality = 0.5 * np.exp(-((speed_error / SPEED_TOLERANCE) ** 2)) + 0.5 * np.exp(
        -((error[:, 2] / TURN_TOLERANCE) ** 2)
    )
    result = {"score": 100.0 * float(quality.sum()) / len(compared)}
    if len(walked):
        x, y, turn = np.abs(error).mean(axis=0)
        result |= {"error_x": x, "error_y": y, "error_speed": speed_error.mean(), "error_turn": turn}
    return result


def test_policy(path: str, terrain: str, seeds: list[int]) -> list[dict]:
    """All episodes of one policy on one kind of ground."""
    with contextlib.redirect_stdout(io.StringIO()):  # mjlab and warp print their setup
        k1 = _robot(terrain)
    controller = NoisyController(k1, Policy(path, threads=1), Command())
    steps = round(EPISODE_S / (k1.model.opt.timestep * k1.decimation))
    change = round(CHANGE_S / (k1.model.opt.timestep * k1.decimation))
    episodes = []
    for kind, (group, fixed) in enumerate(COMMANDS.items()):
        for seed in seeds:
            for number, command in enumerate(fixed or [None]):
                rng = np.random.default_rng([seed, kind, number])
                if command is None:
                    # Only whole parts: in a shorter one at the end, nothing would be left to
                    # compare after SETTLE_S.
                    parts = rng.uniform(CHANGE_LOW, CHANGE_HIGH, (steps // change, 3))
                    commands = parts[np.minimum(np.arange(steps) // change, len(parts) - 1)]
                else:
                    commands = np.tile(command, (steps, 1))
                episodes.append(
                    {
                        "terrain": terrain,
                        "group": group,
                        "command": "random" if command is None else " ".join(f"{v:g}" for v in command),
                        "seed": seed,
                        **run_episode(k1, controller, commands, rng),
                    }
                )
    return episodes


def summarize(episodes: list[dict]) -> dict[str, float]:
    """The metrics of one policy: overall, per ground and per kind of command."""

    def mean(key: str, rows: list[dict]) -> float | None:
        # Each kind of command counts the same, however many commands it has.
        groups: dict[tuple, list[float]] = {}
        for row in rows:
            if key in row:
                groups.setdefault((row["terrain"], row["group"]), []).append(row[key])
        return float(np.mean([np.mean(values) for values in groups.values()])) if groups else None

    def metrics(prefix: str, rows: list[dict]) -> dict[str, float | None]:
        rows = [{**row, "fall_rate": float(row["fell_at_s"] is not None)} for row in rows]
        keys = ("score", "fall_rate", "error_speed", "error_x", "error_y", "error_turn")
        return {prefix + key: mean(key, rows) for key in keys}

    result = metrics("", episodes)
    for terrain in dict.fromkeys(row["terrain"] for row in episodes):
        rows = [row for row in episodes if row["terrain"] == terrain]
        result |= metrics(f"{terrain}/", rows)
        for group in COMMANDS:
            result[f"{terrain}/score_{group}"] = mean("score", [row for row in rows if row["group"] == group])
    return {key: value for key, value in result.items() if value is not None}
