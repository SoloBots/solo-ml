"""Rough terrain, and the curriculum that starts on flat ground.

The ground is a grid of 10 x 10 m patches. Its two kinds of terrain are the ones
B-Human trains the K1 walk on (IsaacGymRL K1.yaml, ``terrain``), half the robots each:

* ``random``: a random height within +-5 cm every 20 cm;
* ``discrete``: plates of 1-2 m that lie up to 2 cm higher or lower than the ground.

B-Human trains on the full roughness from the start. Here each kind comes in levels,
from flat (level 0) to B-Human's full roughness (level 10), and training has two stages:

1. Flat: for the first ``flat_steps`` steps every robot stays on level 0.
2. Rough: robots start on levels 0-2. One that gets through an episode without falling
   and walks most of the way it was told to moves up a level, one that falls or hardly
   moves goes down. Robots that pass the last level continue on a random one, so the
   policy keeps seeing every level, flat ground included.

The steps are counted by mjlab's ``common_step_counter``, which checkpoints keep, so a
requeued job stays in its stage. The levels are not kept: robots climb again from 0-2.

Every patch has a flat rim. A robot that reaches it continues on the opposite rim of
the same patch (``stay_on_patch``), like B-Human's robots at the edge of their terrain.
Without that, a 30 s episode would lead across several levels and off the grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.terrains.heightfield_terrains import HfDiscreteObstaclesTerrainCfg, HfRandomUniformTerrainCfg
from mjlab.terrains.primitive_terrains import BoxFlatTerrainCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainOutput

from k1_walk.state import walk_state

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

PATCH_SIZE = 10.0
RIM_WIDTH = 1.0
LEVELS = 11
MAX_START_LEVEL = 2

# B-Human K1.yaml: random_height 0.1 (peak to peak), discrete_height 0.02.
RANDOM_HEIGHT = 0.05
DISCRETE_HEIGHT = 0.02

# How deep the bumpy ground is. mjlab makes it as thin as the bumps are high (millimeters
# on the first levels), and robots that fall on such a thin sheet get flung away.
BASE_THICKNESS = 2.0

# Share of the commanded distance walked in an episode: at least this to move up,
# less than this moves down.
MOVE_UP_PROGRESS = 0.7
MOVE_DOWN_PROGRESS = 0.5
MIN_COMMANDED_DISTANCE = 1.0

# Robots spawn within 1 m of the patch's center, plus the reach of their feet.
_SPAWN_RADIUS = 1.3


def _flat(cfg: SubTerrainCfg, spec, rng) -> TerrainOutput:
    """Level 0: a plain box, which is what the flat stage trains on."""
    return BoxFlatTerrainCfg(size=cfg.size).function(0.0, spec, rng)


@dataclass(kw_only=True)
class RandomHeightsCfg(HfRandomUniformTerrainCfg):
    """mjlab's random heights with the rim at z = 0 and the spawn point above the bumps.

    mjlab puts the lowest point at z = 0, which lifts the rim by a different height on
    every patch, and the spawn point at the mean height, below half of the bumps.
    """

    def function(self, difficulty, spec, rng):
        if difficulty == 0.0:
            return _flat(self, spec, rng)
        output = super().function(difficulty, spec, rng)
        geometry = output.geometries[0]
        field = geometry.hfield
        field.size[3] = BASE_THICKNESS
        heights = np.array(field.userdata).reshape(field.nrow, field.ncol) * field.size[2]
        heights -= heights[0, 0]  # the corner is part of the rim
        geometry.geom.pos[2] += heights.min()
        center, reach = field.nrow // 2, round(_SPAWN_RADIUS / self.horizontal_scale)
        spawn_area = heights[center - reach : center + reach + 1, center - reach : center + reach + 1]
        output.origin[2] = max(0.0, spawn_area.max())
        return output


@dataclass(kw_only=True)
class PlatesCfg(HfDiscreteObstaclesTerrainCfg):
    """mjlab's discrete obstacles on a thick base."""

    def function(self, difficulty, spec, rng):
        if difficulty == 0.0:
            return _flat(self, spec, rng)
        output = super().function(difficulty, spec, rng)
        output.geometries[0].hfield.size[3] = BASE_THICKNESS
        return output


def rough_terrain(play: bool = False) -> TerrainGeneratorCfg:
    """The grid for training; ``play``: 5 x 5 patches, all at the full roughness."""
    return TerrainGeneratorCfg(
        size=(PATCH_SIZE, PATCH_SIZE),
        border_width=10.0 if play else 2.0,
        curriculum=not play,
        num_rows=5 if play else LEVELS,
        num_cols=5 if play else 2,
        difficulty_range=(1.0, 1.0) if play else (0.0, 1.0),
        sub_terrains={
            "random": RandomHeightsCfg(
                proportion=0.5,
                noise_range=(-RANDOM_HEIGHT, RANDOM_HEIGHT),
                noise_step=0.005,
                downsampled_scale=0.2,
                vertical_scale=0.001,
                border_width=RIM_WIDTH,
                scale_with_difficulty=True,
            ),
            "discrete": PlatesCfg(
                proportion=0.5,
                obstacle_width_range=(1.0, 2.0),
                obstacle_height_range=(0.0, DISCRETE_HEIGHT),
                num_obstacles=10,  # B-Human: 20 on twice the area
                platform_width=3.0,
                vertical_scale=0.001,
                border_width=RIM_WIDTH,
            ),
        },
        add_lights=True,
    )


class FlatThenRough:
    """Curriculum term: which level each robot gets when its episode restarts."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
        self.on_rough = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env: ManagerBasedRlEnv, env_ids, flat_steps: int) -> dict[str, torch.Tensor]:
        terrain = env.scene.terrain
        assert terrain is not None and terrain.cfg.terrain_generator is not None
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        rough = env.common_step_counter >= flat_steps
        if rough:
            levels = terrain.terrain_levels
            entering = env_ids[~self.on_rough[env_ids]]
            staying = env_ids[self.on_rough[env_ids]]
            levels[entering] = torch.randint(0, MAX_START_LEVEL + 1, (len(entering),), device=env.device)
            levels[staying] = self._next_level(env, staying, levels[staying], terrain.max_terrain_level)
            self.on_rough[env_ids] = True
            terrain.env_origins[env_ids] = terrain.terrain_origins[levels[env_ids], terrain.terrain_types[env_ids]]

        level = terrain.terrain_levels.float()
        log = {"rough_stage": torch.tensor(float(rough)), "level": level.mean()}
        for i, name in enumerate(terrain.cfg.terrain_generator.sub_terrains):
            mask = terrain.terrain_types == i
            if mask.any():
                log[f"level_{name}"] = level[mask].mean()
        return log

    @staticmethod
    def _next_level(env: ManagerBasedRlEnv, env_ids: torch.Tensor, level: torch.Tensor, count: int) -> torch.Tensor:
        state = walk_state(env)
        commanded, walked = state.commanded_distance[env_ids], state.walked_distance[env_ids]
        fell = env.termination_manager.terminated[env_ids]
        far_enough = commanded >= MIN_COMMANDED_DISTANCE
        up = ~fell & far_enough & (walked >= MOVE_UP_PROGRESS * commanded)
        down = fell | (far_enough & (walked < MOVE_DOWN_PROGRESS * commanded))
        level = (level + up.long() - down.long()).clamp(min=0)
        return torch.where(level >= count, torch.randint_like(level, count), level)


def stay_on_patch(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    """Step event: moves robots that reach the middle of a patch's rim to the opposite rim."""
    state = walk_state(env)
    robot = state.robot
    edge = 0.5 * (PATCH_SIZE - RIM_WIDTH)
    offset = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    shift = -2.0 * edge * torch.sign(offset) * (offset.abs() > edge)
    moved = shift.any(dim=-1).nonzero().squeeze(-1)
    if len(moved) == 0:
        return
    # Straight in qpos: the link poses are one physics step older (see mjlab's step()).
    xy = robot.indexing.free_joint_q_adr[:2]
    qpos = env.sim.data.qpos
    qpos[moved[:, None], xy] += shift[moved]
    # The next step's foot speed (feet_slip) compares with this position.
    state.feet_pos[moved, :, :2] += shift[moved].unsqueeze(1)
