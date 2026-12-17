"""Several K1s walking with random commands in one MuJoCo scene, with timing.

A load test next to play.py: it shows how fast this computer simulates and draws a
small team, and where the time goes. Every few seconds each robot gets a new random
command from the play ranges (sometimes a stand). Robots that fall are put back.

    uv run python play_many.py path/to/policy.onnx                 # 6 robots, viewer
    uv run python play_many.py policy.onnx --robots 4 --ort-threads 1
    uv run python play_many.py policy.onnx --headless --seconds 20  # no drawing at all

Every two seconds it prints one line like

    rtf 1.00 (max 3.2) | per policy step: physics 4.1 ms, policy 1.2 ms (6 x 0.20) | viewer 9.0 ms/frame, 48 fps

``rtf`` is the real-time factor: 1.00 means the robots move at real speed. ``max`` is
what the simulation alone could reach (simulated time / time spent in physics and
policy): below 1 the CPU is the bottleneck. ``viewer`` is the time one
``viewer.sync()`` takes (copying the scene for drawing); the drawing itself runs in
the viewer's own thread, so a low fps with a good ``max`` points at the graphics
(e.g. software OpenGL under WSL: try GALLIUM_DRIVER=d3d12).

On macOS the viewer needs ``uv run mjpython play_many.py ...``.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np

import k1_walk
from play import K1, RANGES, Command, Controller, plain_rendering
from policy_runtime import Policy

REPORT_EVERY = 2.0  # wall-clock seconds between timing lines


class Quiet(Command):
    """A Command that doesn't print each change (six robots would flood the terminal)."""

    def set(self, value) -> None:
        with self.lock:
            self.value = (
                np.round(
                    np.clip(np.asarray(value, dtype=float), RANGES[:, 0], RANGES[:, 1]),
                    3,
                )
                + 0.0
            )


class Team:
    """N robots, each with its own walker and random command."""

    def __init__(
        self,
        task: str,
        policy: Policy,
        robots: int,
        spacing: float,
        change_every: float,
        seed: int,
    ):
        columns = int(np.ceil(np.sqrt(robots)))
        positions = [
            (
                (i % columns - (columns - 1) / 2) * spacing,
                (i // columns - (robots - 1) // columns / 2) * spacing,
            )
            for i in range(robots)
        ]
        self.k1 = K1(task, positions)
        self.ctrls = [Controller(self.k1, policy, Quiet(), "robot" if i == 0 else f"robot{i}") for i in range(robots)]
        self.rng = np.random.default_rng(seed)
        self.change_every = change_every
        self.next_change = np.zeros(robots)
        self.physics_s = self.policy_s = 0.0
        self.policy_calls = 0
        self.falls = 0

    def reset(self) -> None:
        self.k1.reset()
        for ctrl in self.ctrls:
            ctrl.reset()
        self.next_change[:] = 0.0

    def _new_commands(self) -> None:
        now = self.k1.data.time
        for i, ctrl in enumerate(self.ctrls):
            if now < self.next_change[i]:
                continue
            if self.rng.random() < 0.15:
                ctrl.command.set(np.zeros(3))  # stand now and then
            else:
                ctrl.command.set(self.rng.uniform(RANGES[:, 0], RANGES[:, 1]))
            self.next_change[i] = now + self.change_every * self.rng.uniform(0.5, 1.5)

    def step(self) -> None:
        """One policy step for every robot, then decimation physics steps."""
        self._new_commands()
        start = time.perf_counter()
        for ctrl in self.ctrls:
            ctrl.act()
        middle = time.perf_counter()
        for _ in range(self.k1.decimation):
            self.k1.step()
        end = time.perf_counter()
        self.policy_s += middle - start
        self.physics_s += end - middle
        self.policy_calls += len(self.ctrls)
        if self.k1.data.time > 1.0 and any(self.k1.data.xpos[c.trunk, 2] < 0.25 for c in self.ctrls):
            # Simplest: put the whole team back. Counted and reported.
            self.falls += 1
            self.reset()

    def take_counters(self) -> tuple[float, float, int, int]:
        counters = (self.physics_s, self.policy_s, self.policy_calls, self.falls)
        self.physics_s = self.policy_s = 0.0
        self.policy_calls = self.falls = 0
        return counters


class Report:
    """Prints one timing line every REPORT_EVERY wall-clock seconds."""

    def __init__(self, team: Team) -> None:
        self.team = team
        self.wall = time.perf_counter()
        self.sim = team.k1.data.time
        self.sync_s = 0.0
        self.frames = 0

    def maybe_print(self, force: bool = False) -> None:
        now = time.perf_counter()
        wall = now - self.wall
        if wall < REPORT_EVERY and not force:
            return
        sim = self.team.k1.data.time - self.sim
        physics, policy, calls, falls = self.team.take_counters()
        steps = max(1, round(sim / (self.team.k1.model.opt.timestep * self.team.k1.decimation)))
        if sim <= 0:  # the team was reset in between
            self.wall, self.sim = now, self.team.k1.data.time
            return
        line = (
            f"rtf {sim / wall:.2f} (max {sim / max(physics + policy, 1e-9):.1f}) | per policy step: "
            f"physics {1000 * physics / steps:.1f} ms, policy {1000 * policy / steps:.1f} ms "
            f"({len(self.team.ctrls)} x {1000 * policy / max(calls, 1):.2f})"
        )
        if self.frames:
            line += f" | viewer {1000 * self.sync_s / self.frames:.1f} ms/frame, {self.frames / wall:.0f} fps"
        if falls:
            line += f" | {falls} fall(s), team put back"
        print(line, flush=True)
        self.wall, self.sim = now, self.team.k1.data.time
        self.sync_s, self.frames = 0.0, 0


def run_headless(team: Team, seconds: float) -> None:
    report = Report(team)
    end = team.k1.data.time + seconds
    while team.k1.data.time < end:
        team.step()
        report.maybe_print()
    report.maybe_print(force=True)


def run_viewer(team: Team) -> None:
    import mujoco.viewer

    k1 = team.k1
    dt = k1.model.opt.timestep * k1.decimation
    report = Report(team)
    with mujoco.viewer.launch_passive(k1.model, k1.data) as viewer:
        viewer.cam.lookat[:] = k1.data.qpos[:3] if k1.model.nq else 0.0
        viewer.cam.distance = 6.0
        viewer.cam.elevation = -30.0
        plain_rendering(viewer)
        # Same real-time loop as play.py: several policy steps per frame when behind.
        start_wall, start_sim = time.perf_counter(), k1.data.time
        last_time = k1.data.time
        while viewer.is_running():
            with viewer.lock():
                if k1.data.time < last_time:  # Backspace in the viewer reset the sim
                    team.reset()
                    start_wall, start_sim = time.perf_counter(), k1.data.time
                behind = (time.perf_counter() - start_wall) - (k1.data.time - start_sim)
                if behind > 0.25:
                    start_wall += behind
                    behind = 0.0
                for _ in range(max(1, int(behind / dt))):
                    team.step()
                if k1.data.time < last_time:  # a fall put the team back
                    start_wall, start_sim = time.perf_counter(), k1.data.time
                last_time = k1.data.time
            sync_start = time.perf_counter()
            viewer.sync()
            report.sync_s += time.perf_counter() - sync_start
            report.frames += 1
            report.maybe_print()
            ahead = (k1.data.time - start_sim) - (time.perf_counter() - start_wall)
            if ahead > 0:
                time.sleep(ahead)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", help="policy.onnx from a training run")
    parser.add_argument("--robots", type=int, default=6)
    parser.add_argument("--spacing", type=float, default=1.5, help="metres between start positions")
    parser.add_argument(
        "--change-every",
        type=float,
        default=3.0,
        help="mean seconds between new commands",
    )
    parser.add_argument(
        "--ort-threads",
        type=int,
        default=None,
        help="onnxruntime intra-op threads (default: onnxruntime's choice)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mjlab-task", default="Solo-K1-Walk-Flat", choices=sorted(k1_walk.TASKS))
    parser.add_argument(
        "--headless",
        action="store_true",
        help="no viewer: simulate as fast as possible",
    )
    parser.add_argument("--seconds", type=float, default=20.0, help="simulated seconds with --headless")
    args = parser.parse_args()

    policy = Policy(args.policy, threads=args.ort_threads)
    team = Team(args.mjlab_task, policy, args.robots, args.spacing, args.change_every, args.seed)
    model = team.k1.model
    print(
        f"MuJoCo {mujoco.__version__}: {args.robots} robots, {model.ngeom} geoms, {model.nmesh} meshes, "
        f"physics step {model.opt.timestep * 1000:.0f} ms x {team.k1.decimation}, "
        f"onnxruntime threads {args.ort_threads or 'default'}",
        flush=True,
    )
    if args.headless:
        run_headless(team, args.seconds)
    else:
        run_viewer(team)


if __name__ == "__main__":
    main()
