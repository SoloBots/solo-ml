"""B-Human's fall check plus the per-step state their rewards need.

B-Human (IsaacGymRL, Apache-2.0) ends an episode 0.1 s after the trunk drops
below 0.2 m, and charges ``terminate`` for every step of those 0.1 s. Contacts of
knees, arms or trunk with the ground do not end it, they are penalized
(``collision``). Their rewards also use filtered velocities, the previous step's
values and foot contact. mjlab checks terminations right after physics and
before rewards, so this termination term is where that state is kept up to date;
rewards.py reads it with ``walk_state(env)``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat

from k1_walk.commands import WalkCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

TERMINATE_HEIGHT = 0.20
TERMINATE_TIME = 0.1
TERMINATE_VEL = 400.0  # |root velocity (lin + ang)|^2

# B-Human K1.yaml normalization: velocity filter weights.
FILTER_WEIGHT = 0.1
FILTER_WEIGHT_LOW_SPEED = 0.3
FILTER_WEIGHT_SPEED_RANGE = 0.1


def wrap(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class WalkState:
    """Termination term ``fallen``, and the shared state for the rewards."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
        params = cfg.params
        self.robot: Entity = env.scene[params["asset_name"]]
        self.command_name: str = params["command_name"]
        self.foot_contact_sensor: str = params["foot_contact_sensor"]
        self.collision_sensor: str = params["collision_sensor"]
        self.dt = env.step_dt
        self.leg_ids = torch.tensor(
            self.robot.find_joints(params["leg_joints"], preserve_order=True)[0], device=env.device
        )
        self.foot_ids = torch.tensor(
            self.robot.find_bodies(params["foot_bodies"], preserve_order=True)[0], device=env.device
        )
        self.sole_ids = torch.tensor(
            self.robot.find_sites(params["sole_sites"], preserve_order=True)[0], device=env.device
        )
        n, dev = env.num_envs, env.device
        z3 = lambda *shape: torch.zeros(n, *shape, device=dev)
        self.filtered_lin_vel, self.filtered_ang_vel = z3(3), z3(3)
        self.filtered_ground = z3()
        self.walk_direction = torch.ones(n, device=dev)
        self.terminate_counter = torch.zeros(n, dtype=torch.long, device=dev)
        self.feet_contact = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.last_feet_contact = torch.zeros_like(self.feet_contact)
        self.feet_pos, self.last_feet_pos = z3(2, 3), z3(2, 3)
        self.feet_vel_filtered = z3(2, 3)
        self.feet_roll, self.feet_yaw = z3(2), z3(2)
        self.root_vel, self.last_root_vel = z3(6), z3(6)
        self.joint_vel, self.last_joint_vel = z3(12), z3(12)
        self.base_height = z3()
        self.collisions = z3()
        # This episode's distances for the terrain curriculum (terrain.py).
        self.commanded_distance, self.walked_distance = z3(), z3()
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.env = env

    def command(self) -> WalkCommand:
        term = self.env.command_manager.get_term(self.command_name)
        assert isinstance(term, WalkCommand)
        return term

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.filtered_lin_vel[env_ids] = 0.0
        self.filtered_ang_vel[env_ids] = 0.0
        self.terminate_counter[env_ids] = 0
        self.feet_contact[env_ids] = False
        self.last_feet_contact[env_ids] = False
        self.feet_vel_filtered[env_ids] = 0.0
        self.commanded_distance[env_ids] = 0.0
        self.walked_distance[env_ids] = 0.0
        self.fresh[env_ids] = True

    def __call__(self, env: ManagerBasedRlEnv, **_) -> torch.Tensor:
        self._update(env)
        fallen = self.terminate_counter > round(TERMINATE_TIME / self.dt)
        fallen |= self.root_vel.square().sum(dim=-1) > TERMINATE_VEL
        self._log_falls(env, fallen)
        return fallen

    def _update(self, env: ManagerBasedRlEnv) -> None:
        data = self.robot.data
        twist = self.command().twist
        fresh = self.fresh.unsqueeze(-1)

        # Filtered base velocities: a slow filter while (nearly) standing.
        ratio = (twist.norm(dim=-1) / FILTER_WEIGHT_SPEED_RANGE).clamp(0.0, 1.0)
        weight = (ratio * FILTER_WEIGHT + (1.0 - ratio) * FILTER_WEIGHT_LOW_SPEED).unsqueeze(-1)
        lin_vel, ang_vel = data.root_link_lin_vel_b, data.root_link_ang_vel_b
        self.filtered_lin_vel = lin_vel * weight + self.filtered_lin_vel * (1.0 - weight)
        self.filtered_ang_vel = ang_vel * weight + self.filtered_ang_vel * (1.0 - weight)

        # Distance asked for, and walked in the direction asked for.
        speed = twist[:, :2].norm(dim=-1)
        self.commanded_distance += speed * self.dt
        self.walked_distance += (lin_vel[:, :2] * twist[:, :2]).sum(dim=-1) / speed.clamp(min=1.0e-6) * self.dt

        # How well the walking direction matches the command (1 when nothing to match).
        tracking_ratio = torch.maximum(twist[:, 0].abs(), twist[:, 1].abs()).clamp(max=1.0)
        error = wrap(torch.atan2(lin_vel[:, 1], lin_vel[:, 0]) - torch.atan2(twist[:, 1], twist[:, 0]))
        self.walk_direction = tracking_ratio * torch.exp(-error.square() / 0.5) + (1.0 - tracking_ratio)

        # Feet. Contact comes from the contact sensor (B-Human checks the sole corners).
        found = env.scene[self.foot_contact_sensor].data.found
        self.last_feet_contact = self.feet_contact
        self.feet_contact = found > 0
        feet_pos = data.body_link_pos_w[:, self.foot_ids]
        self.last_feet_pos = torch.where(fresh.unsqueeze(-1), feet_pos, self.feet_pos)
        self.feet_pos = feet_pos
        feet_vel = data.body_link_lin_vel_w[:, self.foot_ids]
        self.feet_vel_filtered = feet_vel * 0.3 + self.feet_vel_filtered * 0.7
        roll, _, yaw = euler_xyz_from_quat(data.body_link_quat_w[:, self.foot_ids].reshape(-1, 4))
        self.feet_roll = wrap(roll).reshape(-1, 2)
        self.feet_yaw = wrap(yaw).reshape(-1, 2)

        # Previous step's velocities for the acceleration penalties.
        root_vel = data.root_link_vel_w
        self.last_root_vel = torch.where(fresh, root_vel, self.root_vel)
        self.root_vel = root_vel
        joint_vel = data.joint_vel[:, self.leg_ids]
        self.last_joint_vel = torch.where(fresh, joint_vel, self.joint_vel)
        self.joint_vel = joint_vel
        self.fresh[:] = False

        # Trunk height above the ground. B-Human filters the terrain height under the
        # trunk; here the ground is where the lower sole is.
        ground = data.site_pos_w[:, self.sole_ids, 2].min(dim=-1).values
        self.filtered_ground = self.filtered_ground * 0.8 + ground * 0.2
        self.base_height = data.root_link_pos_w[:, 2] - self.filtered_ground

        # Bodies other than the feet touching the ground.
        self.collisions = (env.scene[self.collision_sensor].data.found > 0).sum(dim=-1).float()

        low = data.root_link_pos_w[:, 2] - ground < TERMINATE_HEIGHT
        self.terminate_counter += ((self.terminate_counter > 0) | low).long()

    def _log_falls(self, env: ManagerBasedRlEnv, fallen: torch.Tensor) -> None:
        """Falls per second per robot, for robots told to stand and the others."""
        still = self.command().still
        log = env.extras.setdefault("log", {})
        for name, mask in (("standing", still), ("walking", ~still)):
            count = mask.sum()
            if count > 0:
                log[f"Metrics/falls_per_s_{name}"] = (fallen & mask).sum() / count / self.dt


def walk_state(env: ManagerBasedRlEnv, name: str = "fallen") -> WalkState:
    func = env.termination_manager.get_term_cfg(name).func
    assert isinstance(func, WalkState)
    return func


def base_yaw(env: ManagerBasedRlEnv) -> torch.Tensor:
    return euler_xyz_from_quat(walk_state(env).robot.data.root_link_quat_w)[2]


def base_height(
    env: ManagerBasedRlEnv, sole_sites: tuple[str, ...] = ("left_foot_sole", "right_foot_sole")
) -> torch.Tensor:
    """Trunk height above the lower sole, as an observation for the critic."""
    robot: Entity = env.scene["robot"]
    ids = robot.find_sites(sole_sites, preserve_order=True)[0]
    ground = robot.data.site_pos_w[:, ids, 2].min(dim=-1).values
    return (robot.data.root_link_pos_w[:, 2] - ground).unsqueeze(-1)
