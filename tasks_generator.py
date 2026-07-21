#!/usr/bin/env python3
"""
Task schedule generator for the simplified SHARP baseline.

This script pre-computes pickup/delivery tasks so that every planner
(`main_single.py`, TP, PIBT, etc.) can run against an identical workload.
It mirrors the stochastic process used inside `main_single.py`:

* The grid is read to enumerate all pickup (`P`) cells and, if present,
  delivery-only (`D`) cells.
* For each timestep `t ∈ [0, max_generation_time]`, a single task is
  spawned with probability `task_spawn_prob`.
* When at least one `D` exists, pickup locations are drawn from `P` and
  delivery locations from `D`. Otherwise both endpoints are chosen
  uniformly without replacement from the `P` cells.

Generated tasks are written to a JSON file together with metadata that
captures the random seed, map, and parameters. Downstream simulators can
load the file to replay the exact task sequence.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, List, Tuple

from config import Config


Position = Tuple[int, int]


@dataclass(frozen=True)
class GeneratedTask:
    """Lightweight container for a pre-generated MAPD task."""

    task_id: int
    release_time: int
    pickup: Position
    delivery: Position

    def as_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "release_time": self.release_time,
            "pickup": {"x": self.pickup[0], "y": self.pickup[1]},
            "delivery": {"x": self.delivery[0], "y": self.delivery[1]},
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-generate MAPD tasks for main_single.py using Config parameters."
    )
    parser.add_argument("--map", type=str, default=None,
                        help="Grid map path (overrides Config default).")
    parser.add_argument("--task-spawn-prob", type=float, default=None,
                        help="Expected number of tasks spawned per timestep (can exceed 1.0).")
    parser.add_argument("--max-generation-time", type=int, default=None,
                        help="Last timestep where task spawning is attempted.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed used for task generation.")
    parser.add_argument("--max-timesteps", type=int, default=None,
                        help="Maximum simulation timesteps (stored as metadata).")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path. Defaults to tasks/base_tasks_seed{seed}.json.")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite the output file if it already exists.")
    surplus_group = parser.add_mutually_exclusive_group()
    surplus_group.set_defaults(use_surplus_starts_as_pickups=None)
    surplus_group.add_argument("--treat-surplus-starts-as-pickups",
                               dest="use_surplus_starts_as_pickups",
                               action="store_true",
                               help="Treat unassigned start cells (S) as pickup cells (default).")
    surplus_group.add_argument("--keep-surplus-starts",
                               dest="use_surplus_starts_as_pickups",
                               action="store_false",
                               help="Keep unassigned start cells (S) separate from pickup cells.")
    return parser.parse_args()


def load_grid(path: str) -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Map file not found: {path}")
    with open(path, "r", encoding="utf-8") as fp:
        return [line.rstrip("\n") for line in fp if line.strip()]


def extract_pickup_and_delivery_cells(grid: Iterable[str]) -> Tuple[List[Position], List[Position]]:
    pickup_cells: List[Position] = []
    delivery_cells: List[Position] = []
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            if cell == "P":
                pickup_cells.append((x, y))
            elif cell == "D":
                delivery_cells.append((x, y))
    return pickup_cells, delivery_cells


def generate_tasks(pickup_cells: List[Position],
                   delivery_cells: List[Position],
                   spawn_prob: float,
                   max_generation_time: int,
                   has_explicit_delivery_cells: bool) -> List[GeneratedTask]:
    if not pickup_cells:
        raise ValueError("Task generation requires at least one pickup cell in the map.")
    if has_explicit_delivery_cells and not delivery_cells:
        raise ValueError("Task generation requires at least one delivery cell when the map contains D tiles.")
    if not has_explicit_delivery_cells and len(pickup_cells) < 2:
        raise ValueError("Task generation requires at least two pickup cells when using P for both pickup and delivery.")

    def draw_spawn_count(rate: float) -> int:
        if rate <= 0:
            return 0
        whole = math.floor(rate)
        fractional = rate - whole
        count = whole
        if random.random() < fractional:
            count += 1
        return count

    tasks: List[GeneratedTask] = []
    for timestep in range(max_generation_time + 1):
        spawn_count = draw_spawn_count(spawn_prob)
        if spawn_count == 0:
            continue
        if has_explicit_delivery_cells and not delivery_cells:
            continue
        for _ in range(spawn_count):
            if has_explicit_delivery_cells:
                pickup = random.choice(pickup_cells)
                delivery = random.choice(delivery_cells)
                if pickup == delivery:
                    if len(delivery_cells) == 1:
                        continue
                    retry_budget = 5
                    while pickup == delivery and retry_budget > 0:
                        delivery = random.choice(delivery_cells)
                        retry_budget -= 1
                    if pickup == delivery:
                        continue
            else:
                if len(pickup_cells) < 2:
                    continue
                pickup, delivery = random.sample(pickup_cells, 2)
            if pickup == delivery:
                continue
            task = GeneratedTask(
                task_id=len(tasks),
                release_time=timestep,
                pickup=pickup,
                delivery=delivery,
            )
            tasks.append(task)
    return tasks


def determine_output_path(requested: str | None, seed: int) -> str:
    if requested:
        return requested
    os.makedirs("tasks", exist_ok=True)
    return os.path.join("tasks", f"base_tasks_seed{seed}.json")


def main() -> None:
    args = parse_args()
    config = Config.from_args(args)

    random.seed(config.simulation.random_seed)

    grid = load_grid(config.map.grid_map_file)
    pickup_cells, delivery_cells = extract_pickup_and_delivery_cells(grid)
    has_explicit_delivery_cells = len(delivery_cells) > 0
    effective_delivery_cells = delivery_cells if has_explicit_delivery_cells else pickup_cells

    tasks = generate_tasks(
        pickup_cells=pickup_cells,
        delivery_cells=effective_delivery_cells,
        spawn_prob=config.tasks.task_spawn_prob,
        max_generation_time=config.tasks.max_generation_time,
        has_explicit_delivery_cells=has_explicit_delivery_cells,
    )

    output_path = determine_output_path(args.output, config.simulation.random_seed)
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    if os.path.exists(output_path) and not args.force:
        raise FileExistsError(
            f"Output file already exists: {output_path}. "
            "Use --force to overwrite."
        )

    payload = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "map_file": config.map.grid_map_file,
            "seed": config.simulation.random_seed,
            "task_spawn_prob": config.tasks.task_spawn_prob,
            "max_generation_time": config.tasks.max_generation_time,
            "max_timesteps": config.simulation.max_timesteps,
            "pickup_cells": len(pickup_cells),
            "delivery_cells": len(delivery_cells) if has_explicit_delivery_cells else len(pickup_cells),
            "has_explicit_delivery_cells": has_explicit_delivery_cells,
            "num_tasks": len(tasks),
        },
        "tasks": [task.as_dict() for task in tasks],
    }

    with open(output_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    print(f"Generated {len(tasks)} tasks.")
    print(f"Spawn probability: {config.tasks.task_spawn_prob}")
    print(f"Max generation time: {config.tasks.max_generation_time}")
    print(f"Pickup cells available: {len(pickup_cells)}")
    if has_explicit_delivery_cells:
        print(f"Delivery cells available: {len(delivery_cells)}")
    else:
        print("Delivery cells available: (using pickup cells)")
    print(f"Seed: {config.simulation.random_seed}")
    print(f"Output written to: {output_path}")


if __name__ == "__main__":
    main()
