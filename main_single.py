#!/usr/bin/env python3
"""
Simplified SHARP implementation for standard MAPD settings.

This port retains the core SHARP behaviour from main_multi.py—task assignment
driven by SIPP-based feasibility checks and safe-start guarantees—while
omitting all application-specific extensions. It adds logging, metrics
collection, incident detection, and optional animation output for easier
debugging and benchmarking against other MAPD algorithms.
"""

from __future__ import annotations

import argparse
import collections
import heapq
import json
import logging
import math
import os
import time
import random
import subprocess
import sys
import importlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

from config import Config
from graph_analyzer import GraphAnalyzer, TreeStructure
from pibt_engine import PIBTAlgorithm
from pibttp_engine import PIBTTPDecisionEngine
from pibttp_ta_engine import PIBTTPTADecisionEngine
from tp_engine import TokenPassingEngine


Position = Tuple[int, int]
ReservationKey = Tuple[int, Position]


def _manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def visualize_map_structure(map_path: str, output_dir: Path) -> None:
    """Visualize map structure.

    Default: main area vs. tree areas.
    If algo is PIBT-Swap (when env var STRUCTURE_MODE=pibt-swap is set), color DE aisles.
    """
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.colors import BoundaryNorm, ListedColormap
    except ImportError:
        print("matplotlib and numpy are required for --structure", file=sys.stderr)
        return

    map_path = Path(map_path)
    if not map_path.exists():
        print(f"Map file not found: {map_path}", file=sys.stderr)
        return

    with open(map_path, "r", encoding="utf-8") as f:
        grid = [line.rstrip("\n") for line in f if line.strip()]

    if not grid:
        print(f"Map file is empty: {map_path}", file=sys.stderr)
        return

    height = len(grid)
    width = len(grid[0])
    obstacles = {(x, y) for y, row in enumerate(grid) for x, ch in enumerate(row) if ch in {"R", "X"}}

    map_name = map_path.stem
    analyzer = GraphAnalyzer(grid, obstacles, map_name=map_name)

    structure_mode = os.environ.get("STRUCTURE_MODE", "").lower()
    if structure_mode == "pibt-swap":
        # Color by DE aisle id
        data = np.zeros((height, width), dtype=int)
        for y in range(height):
            for x in range(width):
                if (x, y) in obstacles:
                    data[y, x] = -1
        for pos in analyzer.main_area_cells:
            x, y = pos
            data[y, x] = 0
        for de_id, de_struct in analyzer.de_aisles.items():
            for pos in de_struct.cells:
                x, y = pos
                data[y, x] = de_id + 1  # shift to keep non-negative

        max_val = max(data.flatten()) if data.size else 0
        colors = ["#4a4a4a", "#1f77b4"]  # obstacle, main
        # Generate distinct colors for DE aisles
        import matplotlib.cm as cm
        n_de = max_val
        if n_de > 0:
            cmap_de = cm.get_cmap("tab20", n_de)
            colors.extend([cmap_de(i) for i in range(n_de)])
        cmap = ListedColormap(colors)
        # boundaries must be len(colors)+1 at most
        boundaries = [-1.5, -0.5, 0.5] + [i + 0.5 for i in range(1, n_de + 1)]
        norm = BoundaryNorm(boundaries, cmap.N, clip=True)
    else:
        # Default: main area vs tree
        data = np.zeros((height, width), dtype=int)
        for y in range(height):
            for x in range(width):
                if (x, y) in obstacles:
                    data[y, x] = 0
                else:
                    data[y, x] = 1

        for pos in analyzer.cell_to_tree:
            x, y = pos
            data[y, x] = 2

        for pos in analyzer.main_area_cells:
            x, y = pos
            data[y, x] = 1

        cmap = ListedColormap(["#4a4a4a", "#1f77b4", "#2ca02c"])
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    fig_width = max(6, width * 0.25)
    fig_height = max(6, height * 0.25)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.imshow(data, cmap=cmap, norm=norm, origin="upper")
    ax.set_title(f"Map structure: {map_path.stem}")
    ax.set_xticks(np.arange(width))
    ax.set_yticks(np.arange(height))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.grid(which="both", color="lightgray", linewidth=0.5, alpha=0.5)
    ax.set_aspect("equal")

    if structure_mode == "pibt-swap":
        # Mark adjacent intersections and dead-ends
        for de_struct in analyzer.de_aisles.values():
            ax.scatter(de_struct.adjacent_intersection[0], de_struct.adjacent_intersection[1],
                       marker="s", s=80, color="#ffcc00", edgecolors="black", linewidths=0.8, zorder=3)
            ax.scatter(de_struct.dead_end[0], de_struct.dead_end[1],
                       marker="o", s=40, color="#000000", edgecolors="white", linewidths=0.8, zorder=3)
    else:
        for conn in analyzer.connecting_nodes.values():
            ax.scatter(conn[0], conn[1], marker="s", s=80, color="#ffcc00",
                       edgecolors="black", linewidths=0.8, zorder=3)

    if structure_mode == "pibt-swap":
        handles = [
            mpatches.Patch(color="#4a4a4a", label="Obstacle"),
            mpatches.Patch(color="#1f77b4", label="Main area"),
        ]
        # Add DE handles
        for de_id in sorted(analyzer.de_aisles.keys()):
            color_idx = de_id + 2
            handles.append(mpatches.Patch(color=cmap(color_idx), label=f"DE {de_id}"))
        handles.append(mpatches.Patch(color="#ffcc00", label="DE intersection"))
        handles.append(mpatches.Patch(color="#000000", label="DE end"))
    else:
        handles = [
            mpatches.Patch(color="#4a4a4a", label="Obstacle"),
            mpatches.Patch(color="#1f77b4", label="Main area"),
            mpatches.Patch(color="#2ca02c", label="Tree area"),
        ]
        if analyzer.connecting_nodes:
            handles.append(mpatches.Patch(color="#ffcc00", label="Tree junction"))
    ax.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc="upper left")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{map_path.stem}_structure.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved map structure to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simplified SHARP simulator for MAPD benchmarks.")
    parser.add_argument("--map", type=str, default=None,
                        help="Path to grid map file (e.g., map/simple-well-formed.txt).")
    parser.add_argument("--num-agents", type=int, default=None, help="Number of agents.")
    parser.add_argument("--task-spawn-prob", type=float, default=None,
                        help="Expected number of tasks spawned per timestep (can exceed 1.0).")
    parser.add_argument("--max-generation-time", type=int, default=None,
                        help="Latest timestep at which new tasks may be generated.")
    parser.add_argument("--tasks-file", type=str, default=None,
                        help="Optional JSON file with pre-generated tasks.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--window", type=int, default=None,
                        help="Reservation window size for S-wait extension.")
    parser.add_argument("--max-timesteps", type=int, default=None,
                        help="Maximum number of timesteps before aborting.")
    parser.add_argument("--max-simulation-time", type=float, default=None,
                        help="Maximum wall-clock time in seconds before aborting (None = no limit).")
    parser.add_argument("--log-dir", type=str, default=None,
                        help="Directory to store log files.")
    parser.add_argument("--log-level", type=str, default=None,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity level.")
    parser.add_argument("--metrics-path", type=str, default=None,
                        help="Optional path to write metrics JSON.")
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
    parser.add_argument("--animation", action="store_true",
                        help="Enable animation output (automatically generates filename).")
    parser.add_argument("--animation-path", type=str, default=None,
                        help="If provided, output animation (mp4/gif) to this path.")
    parser.add_argument("--animation-max-steps", type=int, default=None,
                        help="Maximum number of timesteps to include in the animation.")
    parser.add_argument("--interpolation-frames", type=int, default=None,
                        help="Number of interpolation frames between timesteps for smooth animation.")
    parser.add_argument("--picture", action="store_true",
                        help="Save a static PNG of the map using the animation color palette (no title).")
    parser.add_argument("--picture-path", type=str, default=None,
                        help="Optional output path for the static map PNG.")
    parser.add_argument("--algo", type=str,
                        choices=["sharp", "sharp-cpp", "adaptive-sharp", "adaptive-sharp-cpp",
                                 "tp", "pibt", "pibttp", "pibttp-ta", "pibt-swap"],
                        default=None,
                        help=("Select planning algorithm: SHARP (sharp), C++-accelerated SHARP (sharp-cpp), "
                              "Adaptive SHARP with dynamic haven repositioning (adaptive-sharp), "
                              "C++-accelerated Adaptive SHARP (adaptive-sharp-cpp), "
                              "Token Passing (tp), PIBT (pibt), PIBTTP (pibttp), PIBTTP-TA (pibttp-ta), "
                              "or PIBT-Swap (pibt-swap). Defaults to config."))
    parser.add_argument("--start-policy", type=str, choices=["exclusive", "shared"], default=None,
                        help="Control whether start cells are exclusive per agent or shared. Defaults to the configuration value.")
    parser.add_argument("--stall-timeout-steps", type=int, default=None,
                        help="Terminate the simulation if no task progress occurs for this many timesteps.")
    parser.add_argument("--structure", action="store_true",
                        help="Visualize map structure and exit. With PIBT-Swap, colors DE aisles.")
    parser.add_argument("--structure-dir", type=str, default=None,
                        help="Optional output directory for structure PNGs (default: map_structure/ next to script).")
    reassign_group = parser.add_mutually_exclusive_group()
    reassign_group.set_defaults(allow_task_reassign=None)
    reassign_group.add_argument("--allow-reassignment", dest="allow_task_reassign", action="store_true",
                                help="Allow reassigning a pending task to a different agent before it is picked up.")
    reassign_group.add_argument("--no-reassignment", dest="allow_task_reassign", action="store_false",
                                help="Disallow reassignment of tasks once locked to an agent (default).")
    return parser.parse_args()


def setup_logger(log_dir: str, level: str, config: Config) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Extract map name from path
    map_path = config.map.grid_map_file
    map_name = os.path.splitext(os.path.basename(map_path))[0]
    map_name = map_name.replace("simple-", "")

    # Determine algorithm name
    algo = getattr(config.simulation, "algo", "sharp")
    algo = algo.lower()

    # Determine task info
    if config.tasks.tasks_file is not None:
        task_info = "preloaded"
    else:
        spawn_prob = config.tasks.task_spawn_prob
        max_gen = config.tasks.max_generation_time
        task_info = f"sp{spawn_prob:.2f}_mg{max_gen}"

    num_agents = config.agents.num_agents

    filename = f"{timestamp}_{algo}_{map_name}_{num_agents}a_{task_info}.log"
    log_path = os.path.join(log_dir, filename)

    logger = logging.getLogger("SHARP")
    logger.setLevel(getattr(logging, level))
    logger.handlers.clear()

    formatter = logging.Formatter(fmt="%(asctime)s [%(levelname)s] %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(getattr(logging, level))
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(getattr(logging, level))
    logger.addHandler(console_handler)

    logger.info("Logging to %s", log_path)
    return logger


@dataclass
class Task:
    task_id: int
    pickup: Position
    delivery: Position
    created_time: int
    assigned_agent: Optional[int] = None
    pickup_time: Optional[int] = None
    completion_time: Optional[int] = None
    pickup_done: bool = False
    status: str = "pending"  # pending -> in_progress -> completed
    locked_agent: Optional[int] = None  # Prevent reassignment once set

    def __repr__(self) -> str:
        return (f"Task(id={self.task_id}, pickup={self.pickup}, delivery={self.delivery}, "
                f"status={self.status}, pickup_done={self.pickup_done}, assigned={self.assigned_agent})")


@dataclass
class Agent:
    agent_id: int
    start_pos: Position
    pos: Position
    haven_pos: Position = field(init=False)
    state: str = "idle"  # idle, busy
    current_task: Optional[int] = None
    returning_to_start: bool = False
    plan: Dict[int, Position] = field(default_factory=dict)
    last_plan_time: int = 0  # Track the last timestep in the plan for optimization
    tp_load_task: bool = False
    pibt_elapsed: int = 0
    pibt_tiebreaker: float = 0.0
    pibt_target_task: Optional[int] = None
    # PIBTTP fields
    pibttp_temporary_priority: bool = False
    pibttp_in_tree: Optional[int] = None
    pibttp_epsilon: float = 0.0
    # PIBT-Swap fields
    swap_task_id: Optional[int] = None  # ID of the swap task (usually initiator's agent_id)
    swap_role: Optional[str] = None  # "initiator", "target", "swept"
    swap_sub_mode: str = "none"  # "retreat", "restraint", "one_push_wait", "one_push_retreat"
    swap_retreat_goal: Optional[Position] = None
    swap_inhibited_aisle: Optional[int] = None
    swap_wait_steps: int = 0  # For one-push mutex or waiting

    def __post_init__(self) -> None:
        self.haven_pos = self.start_pos


    def is_available(self) -> bool:
        return self.state == "idle"


class ReservationTable:
    """Maintains (time, position) reservations for agents."""

    def __init__(self) -> None:
        self._table: Dict[ReservationKey, int] = {}
        # Position-indexed structure for fast lookup by position
        self._by_pos: Dict[Position, Dict[int, int]] = collections.defaultdict(dict)
        # Version counter for cache invalidation
        self._version: int = 0
        # Track per-position versions for fine-grained cache invalidation
        self._pos_versions: Dict[Position, int] = collections.defaultdict(int)
        # Track reservations per agent for fast release operations
        self._agent_entries: Dict[int, Dict[int, Position]] = collections.defaultdict(dict)
        # Reservation pruning cursor (remove entries with time < _pruned_before)
        self._pruned_before: int = 0

    def reserve(self, agent_id: int, entries: Iterable[Tuple[int, Position]]) -> None:
        touched: set[Position] = set()
        for time_step, pos in entries:
            self._table[(time_step, pos)] = agent_id
            self._by_pos[pos][time_step] = agent_id
            self._agent_entries[agent_id][time_step] = pos
            touched.add(pos)
        if touched:
            self._version += 1
            for pos in touched:
                self._pos_versions[pos] += 1

    def release(self, agent_id: int, starting_from: int) -> None:
        agent_map = self._agent_entries.get(agent_id)
        if not agent_map:
            return
        to_remove = [(t, agent_map[t]) for t in list(agent_map.keys()) if t >= starting_from]
        touched: set[Position] = set()
        for t, pos in to_remove:
            agent_map.pop(t, None)
            self._table.pop((t, pos), None)
            self._by_pos[pos].pop(t, None)
            touched.add(pos)
        if not agent_map:
            self._agent_entries.pop(agent_id, None)
        if to_remove:
            self._version += 1
            for pos in touched:
                self._pos_versions[pos] += 1

    def owner(self, time_step: int, pos: Position) -> Optional[int]:
        return self._by_pos.get(pos, {}).get(time_step)

    def version(self) -> int:
        """Returns the current version number for cache invalidation."""
        return self._version

    def position_version(self, pos: Position) -> int:
        """Return per-position version for localized cache invalidation."""
        return self._pos_versions.get(pos, 0)

    def items(self) -> Iterable[Tuple[ReservationKey, int]]:
        return self._table.items()

    def prune_before(self, time_step: int) -> None:
        """Drop reservations with time < time_step to keep the table bounded."""
        if time_step <= self._pruned_before:
            return
        if time_step <= 0:
            self._pruned_before = time_step
            return

        touched: set[Position] = set()

        for t in range(self._pruned_before, time_step):
            for agent_id, agent_map in list(self._agent_entries.items()):
                pos = agent_map.pop(t, None)
                if pos is None:
                    continue
                self._table.pop((t, pos), None)
                pos_map = self._by_pos.get(pos)
                if pos_map is not None:
                    pos_map.pop(t, None)
                    if not pos_map:
                        self._by_pos.pop(pos, None)
                touched.add(pos)
                if not agent_map:
                    self._agent_entries.pop(agent_id, None)

        self._pruned_before = time_step
        if touched:
            self._version += 1
            for pos in touched:
                self._pos_versions[pos] += 1


class SIPPPlanner:
    """Safe Interval Path Planning tailored for the simplified SHARP setting."""

    def __init__(self,
                 reservations: ReservationTable,
                 blocked_static: set[Position],
                 max_time: int,
                 relative_horizon: int,
                 width: int,
                 height: int,
                 metrics: Optional[Dict[str, int]] = None,
                 shared_interval_cache: Optional[Dict[Tuple[Position, int], Tuple[int, List[Tuple[int, int]]]]] = None) -> None:
        self.reservations = reservations
        self.blocked_static = blocked_static
        self.max_time = max_time
        self.relative_horizon = max(0, relative_horizon)
        self.width = width
        self.height = height
        self.metrics = metrics
        # Use shared cache if provided, otherwise create local cache
        self._interval_cache: Dict[Tuple[Position, int], Tuple[int, List[Tuple[int, int]]]] = (
            shared_interval_cache if shared_interval_cache is not None else {}
        )
        self.last_failure_reason: Optional[str] = None
        self.last_failure_context: Optional[Dict[str, object]] = None

    def plan(self,
             agent_id: int,
             start_pos: Position,
             start_time: int,
             goal_pos: Position) -> Optional[List[Tuple[int, Position]]]:
        expanded_nodes = 0
        self.last_failure_reason = None
        self.last_failure_context = None
        deadline = min(self.max_time, start_time + self.relative_horizon)

        if self.metrics is not None:
            self.metrics["planner_calls"] = self.metrics.get("planner_calls", 0) + 1

        def finalize() -> None:
            if self.metrics is not None:
                self.metrics["nodes_expanded"] = self.metrics.get("nodes_expanded", 0) + expanded_nodes

        def record_failure(reason: str, extra_context: Optional[Dict[str, object]] = None) -> None:
            self.last_failure_reason = reason
            context = {
                "agent_id": agent_id,
                "start": start_pos,
                "goal": goal_pos,
                "start_time": start_time,
            }
            if extra_context:
                context.update(extra_context)
            self.last_failure_context = context
            if self.metrics is not None:
                self.metrics["planner_failures"] = self.metrics.get("planner_failures", 0) + 1
                breakdown = self.metrics.get("planner_failure_by_reason")
                if not isinstance(breakdown, dict):
                    breakdown = {}
                breakdown[reason] = breakdown.get(reason, 0) + 1
                self.metrics["planner_failure_by_reason"] = breakdown

        if start_pos == goal_pos:
            finalize()
            return [(start_time, start_pos)]

        start_intervals = self._safe_intervals(agent_id, start_pos)
        valid_start = None
        for idx, (interval_start, interval_end) in enumerate(start_intervals):
            earliest_start = max(start_time, interval_start)
            if earliest_start <= min(interval_end, deadline):
                valid_start = (idx, earliest_start)
                break
        if valid_start is None:
            finalize()
            record_failure(
                "no_start_interval",
                {"details": "start cell blocked/unsafe or beyond horizon", "deadline": deadline},
            )
            return None

        start_idx, adjusted_start_time = valid_start
        Node = collections.namedtuple("Node", "f g pos interval_idx time parent")
        open_set: List[Node] = []
        start_h = _manhattan(start_pos, goal_pos)
        start_node = Node(f=start_h,
                          g=0,
                          pos=start_pos,
                          interval_idx=start_idx,
                          time=adjusted_start_time,
                          parent=None)
        heapq.heappush(open_set, start_node)

        visited: Dict[Tuple[Position, int, int], int] = {}

        while open_set:
            current = heapq.heappop(open_set)
            expanded_nodes += 1
            if current.time > deadline:
                continue
            key = (current.pos, current.interval_idx, current.time)
            if key in visited and visited[key] <= current.g:
                continue
            visited[key] = current.g

            if current.pos == goal_pos:
                path = self._reconstruct_path(current)
                finalize()
                return path

            current_interval = self._safe_intervals(agent_id, current.pos)[current.interval_idx]
            for nxt in self._neighbors(current.pos):
                dest_intervals = self._safe_intervals(agent_id, nxt)
                if not dest_intervals:
                    continue
                for idx, (start, end) in enumerate(dest_intervals):
                    earliest_arrival = max(current.time + 1, start)
                    if earliest_arrival > end or earliest_arrival > deadline:
                        continue
                    wait_time = earliest_arrival - (current.time + 1)
                    depart_time = current.time + wait_time
                    if depart_time > current_interval[1]:
                        continue
                    if not self._edge_is_safe(agent_id, current.pos, nxt, current.time, earliest_arrival):
                        continue
                    g_cost = earliest_arrival - adjusted_start_time
                    h_cost = _manhattan(nxt, goal_pos)
                    next_node = Node(f=g_cost + h_cost,
                                     g=g_cost,
                                     pos=nxt,
                                     interval_idx=idx,
                                     time=earliest_arrival,
                                     parent=current)
                    heapq.heappush(open_set, next_node)

        finalize()
        record_failure("no_path_found", {"details": "exhausted search without safe path", "deadline": deadline})
        return None

    def _reconstruct_path(self, node) -> List[Tuple[int, Position]]:
        sequence: List[Tuple[int, Position]] = []
        while node is not None:
            sequence.append((node.time, node.pos))
            node = node.parent
        sequence.reverse()

        expanded: List[Tuple[int, Position]] = []
        for idx in range(len(sequence) - 1):
            time, pos = sequence[idx]
            next_time, next_pos = sequence[idx + 1]
            expanded.append((time, pos))
            if next_time - time > 1:
                for step in range(time + 1, next_time):
                    expanded.append((step, pos))
            expanded.append((next_time, next_pos))

        if not expanded:
            expanded = sequence
        elif sequence[-1] not in expanded:
            expanded.append(sequence[-1])
        return expanded

    def _safe_intervals(self, agent_id: int, pos: Position) -> List[Tuple[int, int]]:
        if pos in self.blocked_static:
            return []
        cache_key = (pos, agent_id)
        pos_version = self.reservations.position_version(pos)
        cached = self._interval_cache.get(cache_key)
        if cached is not None:
            cached_version, intervals = cached
            if cached_version == pos_version:
                return intervals

        # Use position-indexed lookup for much faster access: O(reservations at pos) instead of O(all reservations)
        pos_reservations = self.reservations._by_pos.get(pos, {})

        # Collect and sort in one pass - reservations are typically added in time order
        # so this is often already sorted or nearly sorted
        blocked_times: List[int] = [
            time for time, owner in pos_reservations.items()
            if owner != agent_id and time <= self.max_time
        ]
        blocked_times.sort()  # Use built-in Timsort (efficient for nearly-sorted data)

        # Build intervals from blocked times
        intervals: List[Tuple[int, int]] = []
        current_start = 0
        for blocked in blocked_times:
            if blocked < current_start:
                continue
            if current_start <= blocked - 1:
                intervals.append((current_start, blocked - 1))
            current_start = blocked + 1

        if current_start <= self.max_time:
            intervals.append((current_start, self.max_time))

        self._interval_cache[cache_key] = (pos_version, intervals)
        return intervals

    def _edge_is_safe(self,
                      agent_id: int,
                      src: Position,
                      dst: Position,
                      depart_time: int,
                      arrival_time: int) -> bool:
        if arrival_time <= depart_time:
            return False
        # Prevent swap conflicts (agent A moves src->dst while B moves dst->src)
        occupant_at_depart_dest = self.reservations.owner(depart_time, dst)
        occupant_at_arrival_src = self.reservations.owner(arrival_time, src)
        occupant_at_arrival_dest = self.reservations.owner(arrival_time, dst)

        if occupant_at_arrival_dest is not None and occupant_at_arrival_dest != agent_id:
            return False
        if (occupant_at_depart_dest is not None and occupant_at_arrival_src is not None and
                occupant_at_depart_dest == occupant_at_arrival_src and occupant_at_depart_dest != agent_id):
            return False
        return True

    def _neighbors(self, pos: Position) -> List[Position]:
        x, y = pos
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [
            (nx, ny) for nx, ny in candidates
            if 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in self.blocked_static
        ]


class CppSIPPPlanner:
    """C++ accelerated SIPP wrapper using sharp_cpp_ext."""

    def __init__(self,
                 reservations: ReservationTable,
                 blocked_static: set[Position],
                 max_time: int,
                 relative_horizon: int,
                 width: int,
                 height: int,
                 metrics: Optional[Dict[str, int]] = None,
                 shared_interval_cache: Optional[Dict[Tuple[Position, int], Tuple[int, List[Tuple[int, int]]]]] = None) -> None:
        self.reservations = reservations
        self.blocked_static = blocked_static
        self.max_time = max_time
        self.relative_horizon = max(0, relative_horizon)
        self.width = width
        self.height = height
        self.metrics = metrics
        self.last_failure_reason: Optional[str] = None
        self.last_failure_context: Optional[Dict[str, object]] = None
        self._module = None

    def _ensure_module(self) -> None:
        if self._module is not None:
            return
        try:
            self._module = importlib.import_module("sharp_cpp_ext")
            return
        except ImportError:
            build_script = Path(__file__).resolve().parent / "setup_sharp_cpp.py"
            result = subprocess.run(
                [sys.executable, str(build_script), "build_ext", "--inplace"],
                cwd=build_script.parent,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"Failed to build sharp_cpp_ext: {result.stderr.strip()}")
            self._module = importlib.import_module("sharp_cpp_ext")

    def _record_failure(self, reason: str, context: Optional[Dict[str, object]] = None) -> None:
        self.last_failure_reason = reason
        self.last_failure_context = context or {}
        if self.metrics is not None:
            self.metrics["planner_failures"] = self.metrics.get("planner_failures", 0) + 1
            breakdown = self.metrics.get("planner_failure_by_reason")
            if not isinstance(breakdown, dict):
                breakdown = {}
            breakdown[reason] = breakdown.get(reason, 0) + 1
            self.metrics["planner_failure_by_reason"] = breakdown

    def plan(self,
             agent_id: int,
             start_pos: Position,
             start_time: int,
             goal_pos: Position) -> Optional[List[Tuple[int, Position]]]:
        self.last_failure_reason = None
        self.last_failure_context = None
        deadline = min(self.max_time, start_time + self.relative_horizon)
        if self.metrics is not None:
            self.metrics["planner_calls"] = self.metrics.get("planner_calls", 0) + 1

        try:
            self._ensure_module()
        except Exception as exc:  # noqa: BLE001
            self._record_failure("cpp_build_failed", {"error": str(exc)})
            return None

        try:
            path = self._module.plan_sipp(
                self.width,
                self.height,
                self.blocked_static,
                self.reservations._by_pos,
                deadline,
                agent_id,
                start_pos[0],
                start_pos[1],
                start_time,
                goal_pos[0],
                goal_pos[1],
            )
        except Exception as exc:  # noqa: BLE001
            self._record_failure("cpp_runtime_error", {"error": str(exc)})
            return None

        if path is None:
            self._record_failure("no_path_found", {"start": start_pos, "goal": goal_pos, "start_time": start_time, "deadline": deadline})
            return None

        return path


class STAAStarPlanner:
    """Space-time A* planner tailored for Token Passing."""

    def __init__(self,
                 reservations: ReservationTable,
                 blocked_static: set[Position],
                 max_time: int,
                 width: int,
                 height: int,
                 metrics: Optional[Dict[str, int]] = None,
                 conflict_table: Optional[List[Dict[Position, int]]] = None,
                 token_paths: Optional[Dict[int, List[Position]]] = None) -> None:
        self.reservations = reservations
        self.blocked_static = blocked_static
        self.max_time = max_time
        self.width = width
        self.height = height
        self.metrics = metrics
        self.conflict_table = conflict_table if conflict_table is not None else []
        self.token_paths = token_paths if token_paths is not None else {}

    def plan(self,
             agent_id: int,
             start_pos: Position,
             start_time: int,
             goal_pos: Position) -> Optional[List[Tuple[int, Position]]]:
        endpoint_limits = self._compute_endpoint_limits(agent_id)
        if self.metrics is not None:
            self.metrics["stastar_calls"] = self.metrics.get("stastar_calls", 0) + 1

        Node = collections.namedtuple("Node", "f g time pos parent")
        open_set: List[Node] = []
        start_h = _manhattan(start_pos, goal_pos)
        heapq.heappush(open_set, Node(f=start_h,
                                      g=0,
                                      time=start_time,
                                      pos=start_pos,
                                      parent=None))

        visited: Dict[Tuple[Position, int], int] = {}
        max_constraint_time = self._max_constraint_time(agent_id, goal_pos, start_time)

        nodes_expanded = 0
        while open_set:
            current = heapq.heappop(open_set)
            nodes_expanded += 1
            key = (current.pos, current.time)
            if key in visited and visited[key] <= current.g:
                continue
            visited[key] = current.g

            if current.pos == goal_pos and current.time > max_constraint_time:
                if self.metrics is not None:
                    self.metrics["stastar_nodes"] = self.metrics.get("stastar_nodes", 0) + nodes_expanded
                return self._reconstruct(current)

            next_time = current.time + 1
            if next_time > self.max_time:
                continue

            for nxt in self._neighbors(current.pos):
                if self._is_blocked(agent_id, current.pos, nxt, current.time, next_time, endpoint_limits):
                    continue
                g_cost = current.g + 1
                h_cost = _manhattan(nxt, goal_pos)
                heapq.heappush(open_set, Node(f=g_cost + h_cost,
                                              g=g_cost,
                                              time=next_time,
                                              pos=nxt,
                                              parent=current))

            # waiting in place
            if not self._is_blocked(agent_id, current.pos, current.pos, current.time, next_time, endpoint_limits):
                g_cost = current.g + 1
                h_cost = _manhattan(current.pos, goal_pos)
                heapq.heappush(open_set, Node(f=g_cost + h_cost,
                                              g=g_cost,
                                              time=next_time,
                                              pos=current.pos,
                                              parent=current))

        if self.metrics is not None:
            self.metrics["stastar_nodes"] = self.metrics.get("stastar_nodes", 0) + nodes_expanded
        return None

    def _max_constraint_time(self,
                             agent_id: int,
                             goal: Position,
                             current_time: int) -> int:
        constraint_time = current_time
        for other_id, path in self.token_paths.items():
            if other_id == agent_id:
                continue
            for idx in range(len(path) - 1, constraint_time, -1):
                if path[idx] == goal:
                    constraint_time = max(constraint_time, idx)
                    break
        return constraint_time

    def _compute_endpoint_limits(self, agent_id: int) -> Dict[Position, Tuple[int, int]]:
        limits: Dict[Position, Tuple[int, int]] = {}
        for other_id, path in self.token_paths.items():
            if other_id == agent_id or not path:
                continue
            limits[path[-1]] = (other_id, len(path) - 1)
        return limits

    def _is_blocked(self,
                    agent_id: int,
                    src: Position,
                    dst: Position,
                    depart_time: int,
                    arrival_time: int,
                    endpoint_limits: Dict[Position, Tuple[int, int]]) -> bool:
        if dst in self.blocked_static:
            return True
        endpoint_info = endpoint_limits.get(dst)
        if endpoint_info is not None:
            owner, end_time = endpoint_info
            if owner != agent_id and arrival_time > end_time:
                return True
        occupant = self._conflict_owner(arrival_time, dst)
        if occupant is not None and occupant != agent_id:
            return True
        if src != dst:
            other_at_src = self._conflict_owner(depart_time, dst)
            other_future = self._conflict_owner(arrival_time, src)
            if (other_at_src is not None and other_future is not None and
                    other_at_src == other_future and other_at_src != agent_id):
                return True
        return False

    def _conflict_owner(self, time_step: int, pos: Position) -> Optional[int]:
        if time_step < 0:
            return None
        if time_step < len(self.conflict_table):
            return self.conflict_table[time_step].get(pos)
        return None

    def _neighbors(self, pos: Position) -> List[Position]:
        x, y = pos
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        result: List[Position] = []
        for nx, ny in candidates:
            if 0 <= nx < self.width and 0 <= ny < self.height:
                if (nx, ny) not in self.blocked_static:
                    result.append((nx, ny))
        return result

    def _reconstruct(self, node) -> List[Tuple[int, Position]]:
        sequence: List[Tuple[int, Position]] = []
        while node is not None:
            sequence.append((node.time, node.pos))
            node = node.parent
        sequence.reverse()
        return sequence


class SharpSimulator:
    def __init__(self, config: Config, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger

        self.grid: List[str] = []
        self.width = 0
        self.height = 0
        self.obstacles: set[Position] = set()
        self.start_cells: List[Position] = []
        self.pickup_cells: List[Position] = []
        self.delivery_cells: List[Position] = []
        self.assigned_start_positions: set[Position] = set()
        # Dynamic haven tracking (used by adaptive-sharp; populated for all algorithms)
        self.haven_owner: Dict[Position, int] = {}
        self._pending_haven_release: Dict[int, Position] = {}
        self.use_surplus_starts_as_pickups = config.map.use_surplus_starts_as_pickups
        self.algo: str = getattr(config.simulation, "algo", "sharp").lower()
        self.allow_task_reassign: bool = getattr(config.simulation, "allow_task_reassign", False)
        if self.algo not in {"sharp", "sharp-cpp", "adaptive-sharp", "adaptive-sharp-cpp", "tp", "pibt", "pibttp", "pibttp-ta", "pibt-swap"}:
            raise ValueError(f"Unsupported algorithm '{self.algo}'.")
        self.start_policy: str = getattr(config.map, "start_policy", "exclusive").lower()
        self.planner_stats: Dict[str, int] = {"planner_calls": 0, "nodes_expanded": 0}
        self.agent_total_timesteps: Dict[int, int] = collections.defaultdict(int)
        self.agent_active_timesteps: Dict[int, int] = collections.defaultdict(int)
        self.agent_moving_timesteps: Dict[int, int] = collections.defaultdict(int)
        self.computation_time: float = 0.0
        self.sipp_failure_events: List[Dict[str, object]] = []
        self.haven_switch_count: int = 0
        self.haven_choice_failures: int = 0

        self._load_map(config.map.grid_map_file)
        self._neighbor_cache: Dict[Position, List[Position]] = {}  # Pre-computed neighbor graph
        self.graph_diameter = self._compute_graph_diameter()
        self.logger.info("Graph diameter (free cells): %d", self.graph_diameter)
        self.core_diameter = self._compute_core_diameter()
        self.sipp_relative_horizon = self.core_diameter + 1
        self.logger.info(
            "Core diameter diam(G[F])=%d; per-call SIPP horizon T_max=%d",
            self.core_diameter,
            self.sipp_relative_horizon,
        )
        self.has_explicit_delivery_cells = bool(self.delivery_cells)
        if len(self.start_cells) < config.agents.num_agents:
            raise ValueError("Map does not contain enough S cells for the requested number of agents.")

        random.seed(config.simulation.random_seed)
        self._pibt_random = random.Random(config.simulation.random_seed)

        self.current_time = 0
        self.tasks: List[Task] = []
        self.completed_tasks: List[Task] = []
        self.total_tasks_generated = 0
        self.reservations = ReservationTable()
        self.agents: List[Agent] = []

        # Pre-generated task handling
        self.use_preloaded_tasks = self.config.tasks.tasks_file is not None
        self.preloaded_tasks_path = self.config.tasks.tasks_file
        self.preloaded_schedule: List[Dict[str, object]] = []
        self._preloaded_cursor = 0
        self.preloaded_max_generation_time: Optional[int] = None
        self.preloaded_metadata: Dict[str, object] = {}

        # History & metrics
        self.agent_positions_history: Dict[int, Dict[int, Position]] = {}
        self.state_history: List[Dict[str, object]] = []
        self.total_distance: Dict[int, int] = collections.defaultdict(int)
        self.vertex_collisions: List[Tuple[int, Position, Tuple[int, ...]]] = []
        self.edge_collisions: List[Tuple[int, Tuple[int, int], Position, Position]] = []
        self.teleportations: List[Tuple[int, int, Position, Position]] = []
        self.animation_path = config.output.animation_path
        self.animation_max_steps = config.output.animation_max_steps
        self.picture_path = config.output.picture_path
        self.metrics_path = config.output.metrics_path
        self.success = False
        self._stall_detected = False
        self._last_progress_time = 0
        # Distance cache now stores single-source BFS fields keyed by start cell
        self._distance_cache: Dict[Position, Dict[Position, int]] = {}
        # Planner caches per agent for reuse
        self._agent_planners: Dict[int, SIPPPlanner] = {}
        self._agent_blocked_cells: Dict[int, set[Position]] = {}

        # Shared SIPP interval cache for performance optimization
        self._sipp_interval_cache: Dict[Tuple[Position, int], Tuple[int, List[Tuple[int, int]]]] = {}
        # TP/PIBT state
        self.tp_token: Dict[int, List[Position]] = {}
        self.tp_conflict_table: List[Dict[Position, int]] = []
        self._tp_initialized = False
        self._pibt_next_positions: Dict[int, Position] = {}
        self._pibt_current_goals: Dict[int, Position] = {}
        # PIBTTP state
        self.pibttp_engine: Optional[PIBTTPDecisionEngine] = None
        self.pibttp_ta_engine: Optional[PIBTTPTADecisionEngine] = None
        self._pibttp_next_positions: Dict[int, Position] = {}
        self._pibttp_current_goals: Dict[int, Position] = {}
        # PIBT-Swap state
        self.pibt_swap_engine: Optional[PIBTSwapDecisionEngine] = None
        self.graph_analyzer: Optional[GraphAnalyzer] = None

        if self.use_preloaded_tasks:
            self._load_precomputed_tasks(self.preloaded_tasks_path)

        self._init_agents(config.agents.num_agents)
        self._initialize_agent_planner_data()
        self._finalize_pickup_delivery_cells()
        
        # Initialize graph analyzer if needed (for PIBTTP/PIBTTP-TA/PIBT-Swap)
        if self.algo in ["pibttp", "pibttp-ta", "pibt-swap"]:
            map_path = Path(config.map.grid_map_file)
            map_name = map_path.stem
            self.graph_analyzer = GraphAnalyzer(self.grid, self.obstacles, map_name=map_name)
            self.logger.info("Graph analysis: main_area cells=%d, trees=%d",
                           len(self.graph_analyzer.main_area_cells), len(self.graph_analyzer.trees))
            for tree in self.graph_analyzer.trees.values():
                self.logger.info("  Tree %d: cells=%d, connecting_node=%s",
                               tree.tree_id, len(tree.cells), tree.connecting_node)
        graph_based_horizon = 3 * self.graph_diameter
        self.max_time = max(config.simulation.max_timesteps, graph_based_horizon)
        self.logger.info(
            "Planning horizon set to %d (max_timesteps=%d, graph_based=%d)",
            self.max_time,
            config.simulation.max_timesteps,
            graph_based_horizon,
        )

        # Algorithm engines
        self.tp_engine = TokenPassingEngine(self, STAAStarPlanner)
        self.pibt_algorithm = PIBTAlgorithm(self)

        self._record_state(0, include_tasks=True)
        self._check_for_incidents(0)

    def run(self) -> None:
        if self.use_preloaded_tasks:
            total_preloaded = len(self.preloaded_schedule)
            self.logger.info("Starting simulation: agents=%d, tasks_file=%s (preloaded_tasks=%d), map=%s, algo=%s, start_policy=%s",
                             len(self.agents),
                             self.preloaded_tasks_path,
                             total_preloaded,
                             self.config.map.grid_map_file,
                             self.algo,
                             self.start_policy)
        else:
            self.logger.info("Starting simulation: agents=%d, spawn_prob=%.3f, max_generation_time=%d, map=%s, algo=%s, start_policy=%s",
                             len(self.agents),
                             self.config.tasks.task_spawn_prob,
                             self.config.tasks.max_generation_time,
                             self.config.map.grid_map_file,
                             self.algo,
                             self.start_policy)
        start_wall = time.perf_counter()
        max_sim_time = self.config.simulation.max_simulation_time
        timeout_reached = False
        stall_detected = False
        stall_limit = self.config.simulation.stall_timeout_steps

        while self.current_time < self.config.simulation.max_timesteps:
            self.reservations.prune_before(self.current_time)
            # Check timeout
            if max_sim_time is not None:
                elapsed = time.perf_counter() - start_wall
                if elapsed > max_sim_time:
                    self.logger.warning("Maximum simulation time (%.2f seconds) exceeded - terminating simulation", max_sim_time)
                    timeout_reached = True
                    break

            self.logger.debug("=== Timestep %d (%s) ===", self.current_time, self.algo)
            self._maybe_spawn_task()
            if not self._assign_tasks_for_algo():
                self.logger.error("Deadlock detected at timestep %d - terminating simulation", self.current_time)
                break
            self._execute_moves_for_algo()
            self._update_agent_states()
            if self.algo in {"pibttp", "pibttp-ta"} and self.tasks:
                self._log_active_tasks()
            self._finalize_completed_tasks()
            self._refresh_last_state_tasks()
            self._ensure_start_waits()
            self._update_agent_utilization_metrics()

            if (stall_limit is not None and self.tasks and
                    self.current_time - self._last_progress_time >= stall_limit):
                # Emit a detailed snapshot before declaring stall
                self._log_stall_snapshot()
                self.logger.warning(
                    "No task progress for %d timesteps (last progress at t=%d) - terminating simulation",
                    stall_limit,
                    self._last_progress_time,
                )
                stall_detected = True
                self._stall_detected = True
                break

            if self._all_tasks_completed():
                self.logger.info("All tasks completed at timestep %d", self.current_time)
                break

            self.current_time += 1

        self.computation_time = time.perf_counter() - start_wall
        self._finalize_results(timeout_reached=timeout_reached, stall_detected=stall_detected)

    def _assign_tasks_for_algo(self) -> bool:
        """Assign tasks using the configured algorithm. Returns False on deadlock."""
        if self.algo in {"sharp", "sharp-cpp"}:
            self._assign_tasks_sharp()
            return True
        if self.algo in {"adaptive-sharp", "adaptive-sharp-cpp"}:
            self._assign_tasks_adaptive_sharp()
            return True
        if self.algo == "tp":
            return self.tp_engine.assign_tasks()
        if self.algo == "pibt":
            self.pibt_algorithm.assign_tasks()
            return True
        if self.algo == "pibttp":
            self._assign_tasks_pibttp()
            return True
        if self.algo == "pibttp-ta":
            self._assign_tasks_pibttp_ta()
            return True
        if self.algo == "pibt-swap":
            self._assign_tasks_pibt_swap()
            return True
        raise ValueError(f"Unsupported algorithm '{self.algo}'.")

    def _execute_moves_for_algo(self) -> None:
        if self.algo in {"sharp", "sharp-cpp", "adaptive-sharp", "adaptive-sharp-cpp"}:
            self._execute_moves_sharp()
        elif self.algo == "tp":
            self.tp_engine.execute_moves()
        elif self.algo == "pibt":
            self.pibt_algorithm.execute_moves()
        elif self.algo == "pibttp":
            self._execute_moves_pibttp()
        elif self.algo == "pibttp-ta":
            self._execute_moves_pibttp_ta()
        elif self.algo == "pibt-swap":
            self._execute_moves_pibt_swap()
        else:
            raise ValueError(f"Unsupported algorithm '{self.algo}'.")

    # ------------------------------------------------------------------ #
    # Initialization utilities
    # ------------------------------------------------------------------ #
    def _load_map(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            self.grid = [line.rstrip("\n") for line in f if line.strip()]
        self.height = len(self.grid)
        self.width = len(self.grid[0]) if self.grid else 0

        for y, row in enumerate(self.grid):
            for x, cell in enumerate(row):
                pos = (x, y)
                if cell in {"R", "X"}:
                    self.obstacles.add(pos)
                elif cell == "S":
                    self.start_cells.append(pos)
                elif cell == "P":
                    self.pickup_cells.append(pos)
                elif cell == "D":
                    self.delivery_cells.append(pos)

        self.start_cells.sort(key=lambda p: (p[1], p[0]))
        self.pickup_cells.sort(key=lambda p: (p[1], p[0]))
        self.delivery_cells.sort(key=lambda p: (p[1], p[0]))
        self.logger.info("Loaded map %s (%dx%d). Obstacles=%d, S=%d, P=%d, D=%d",
                         path, self.width, self.height,
                         len(self.obstacles), len(self.start_cells),
                         len(self.pickup_cells), len(self.delivery_cells))

    def _load_precomputed_tasks(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        tasks_data = payload.get("tasks")
        if not isinstance(tasks_data, list):
            raise ValueError(f"Expected 'tasks' list in {path}")

        schedule: List[Dict[str, object]] = []
        for idx, entry in enumerate(tasks_data):
            if not isinstance(entry, dict):
                raise ValueError(f"Task entry at index {idx} is not an object in {path}")
            try:
                release_time = int(entry["release_time"])
                pickup_dict = entry["pickup"]
                delivery_dict = entry["delivery"]
            except KeyError as exc:
                raise ValueError(f"Missing key {exc} in task entry {idx} of {path}") from exc

            try:
                pickup_pos = (int(pickup_dict["x"]), int(pickup_dict["y"]))
                delivery_pos = (int(delivery_dict["x"]), int(delivery_dict["y"]))
            except (TypeError, KeyError) as exc:
                raise ValueError(f"Invalid pickup/delivery coordinates in task entry {idx} of {path}") from exc
            if pickup_pos == delivery_pos:
                raise ValueError(
                    f"Pickup and delivery coincide for task entry {idx} at {pickup_pos} in {path}"
                )

            task_id = entry.get("task_id", idx)
            schedule.append({
                "task_id": int(task_id),
                "release_time": release_time,
                "pickup": pickup_pos,
                "delivery": delivery_pos,
            })

        schedule.sort(key=lambda item: (item["release_time"], item["task_id"]))
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        max_release = schedule[-1]["release_time"] if schedule else None

        self.preloaded_schedule = schedule
        self._preloaded_cursor = 0
        self.preloaded_metadata = metadata
        if "max_generation_time" in metadata:
            try:
                self.preloaded_max_generation_time = int(metadata["max_generation_time"])
            except (TypeError, ValueError):
                self.preloaded_max_generation_time = None

        self.logger.info("Loaded %d pre-generated tasks from %s (max_release=%s)",
                         len(schedule), path, max_release if max_release is not None else "-")

    def _init_agents(self, num_agents: int) -> None:
        start_positions = random.sample(self.start_cells, num_agents)
        self.assigned_start_positions = set(start_positions)
        self.haven_owner = {}
        self._pending_haven_release = {}
        # Ensure unique epsilons (Issue #4)
        epsilons = random.sample(range(1, 1000000), num_agents)
        for agent_id, start_pos in enumerate(start_positions):
            agent = Agent(agent_id=agent_id, start_pos=start_pos, pos=start_pos)
            agent.pibt_tiebreaker = random.random()
            agent.pibttp_epsilon = epsilons[agent_id] / 1000000.0
            self.agents.append(agent)
            self.haven_owner[agent.haven_pos] = agent.agent_id
            base_entries = [(0, start_pos)]
            agent.plan[0] = start_pos
            self.reservations.reserve(agent_id, base_entries)
            initial_plan = list(base_entries)
            for dt in range(1, self.config.agents.window_size + 1):
                initial_plan.append((dt, start_pos))
                agent.plan[dt] = start_pos
            self.reservations.reserve(agent_id, initial_plan[1:])
            agent.last_plan_time = self.config.agents.window_size
        self.logger.info("Initialized %d agents.", num_agents)

    def _finalize_pickup_delivery_cells(self) -> None:
        if self.use_surplus_starts_as_pickups:
            extra_starts = [pos for pos in self.start_cells if pos not in self.assigned_start_positions]
            if extra_starts:
                for pos in extra_starts:
                    if pos not in self.pickup_cells:
                        self.pickup_cells.append(pos)
        self.pickup_cells = sorted(set(self.pickup_cells), key=lambda p: (p[1], p[0]))
        if self.has_explicit_delivery_cells:
            self.delivery_cells = sorted(set(self.delivery_cells), key=lambda p: (p[1], p[0]))
        else:
            self.delivery_cells = list(self.pickup_cells)
        self.logger.info("Pickup cells (effective): %d, Delivery cells (effective): %d",
                         len(self.pickup_cells), len(self.delivery_cells))

    def _initialize_agent_planner_data(self) -> None:
        """Precompute blocked-cell sets for each agent to avoid rebuilding every assignment."""
        for agent in self.agents:
            blocked = set(self.obstacles)
            if self.algo in {"adaptive-sharp", "adaptive-sharp-cpp"}:
                for haven_pos, owner in self.haven_owner.items():
                    if owner != agent.agent_id:
                        blocked.add(haven_pos)
            elif self.start_policy == "exclusive":
                for s_pos in self.assigned_start_positions:
                    if s_pos != agent.start_pos:
                        blocked.add(s_pos)
            self._agent_blocked_cells[agent.agent_id] = blocked

    def _refresh_adaptive_haven_blocking(self) -> None:
        """Refresh per-agent blocked sets after haven claims/releases (adaptive-sharp only)."""
        if self.algo not in {"adaptive-sharp", "adaptive-sharp-cpp"}:
            return
        for agent in self.agents:
            blocked = self._agent_blocked_cells.get(agent.agent_id)
            if blocked is None:
                blocked = set()
                self._agent_blocked_cells[agent.agent_id] = blocked
                planner = self._agent_planners.get(agent.agent_id)
                if planner is not None:
                    planner.blocked_static = blocked
            blocked.clear()
            blocked.update(self.obstacles)
            for haven_pos, owner in self.haven_owner.items():
                if owner != agent.agent_id:
                    blocked.add(haven_pos)

    def _set_agent_haven(self, agent: Agent, new_haven: Position) -> None:
        """Update an agent's current haven (adaptive-sharp)."""
        if self.algo not in {"adaptive-sharp", "adaptive-sharp-cpp"}:
            return
        old_haven = agent.haven_pos
        if new_haven == old_haven:
            return

        existing_owner = self.haven_owner.get(new_haven)
        if existing_owner is not None and existing_owner != agent.agent_id:
            raise RuntimeError(
                f"Cannot assign haven {new_haven} to agent {agent.agent_id}; owned by agent {existing_owner}"
            )

        agent.haven_pos = new_haven
        self.haven_owner[new_haven] = agent.agent_id
        self.haven_switch_count += 1

        if self.haven_owner.get(old_haven) == agent.agent_id:
            if agent.pos == old_haven:
                # Keep old haven exclusive until the agent leaves it.
                self._pending_haven_release[agent.agent_id] = old_haven
            else:
                # Agent already left old haven; release immediately.
                self.haven_owner.pop(old_haven, None)

        self._refresh_adaptive_haven_blocking()

    def _process_pending_haven_releases(self) -> None:
        """Release old havens after the owning agent departs (adaptive-sharp)."""
        if self.algo not in {"adaptive-sharp", "adaptive-sharp-cpp"}:
            return
        if not self._pending_haven_release:
            return
        released_any = False
        for agent_id, old_haven in list(self._pending_haven_release.items()):
            if agent_id < 0 or agent_id >= len(self.agents):
                self._pending_haven_release.pop(agent_id, None)
                continue
            agent = self.agents[agent_id]
            if agent.pos == old_haven:
                continue
            if self.haven_owner.get(old_haven) == agent_id:
                self.haven_owner.pop(old_haven, None)
                released_any = True
            self._pending_haven_release.pop(agent_id, None)
        if released_any:
            self._refresh_adaptive_haven_blocking()

    # ------------------------------------------------------------------ #
    # Task generation and assignment
    # ------------------------------------------------------------------ #
    def _draw_spawn_count(self, rate: float) -> int:
        if rate <= 0:
            return 0
        whole = math.floor(rate)
        fractional = max(0.0, rate - whole)
        count = whole
        if random.random() < fractional:
            count += 1
        return count

    def _maybe_spawn_task(self) -> None:
        if self.use_preloaded_tasks:
            spawned = 0
            total_preloaded = len(self.preloaded_schedule)
            while self._preloaded_cursor < total_preloaded:
                entry = self.preloaded_schedule[self._preloaded_cursor]
                release_time = entry["release_time"]
                if release_time > self.current_time:
                    break
                task = Task(task_id=entry["task_id"],
                            pickup=entry["pickup"],
                            delivery=entry["delivery"],
                            created_time=release_time)
                self.tasks.append(task)
                self.total_tasks_generated += 1
                self._preloaded_cursor += 1
                spawned += 1
                self.logger.info("[T=%d] Loaded %s from pre-generated schedule",
                                 self.current_time, task)
            return

        if self.current_time > self.config.tasks.max_generation_time:
            return
        spawn_count = self._draw_spawn_count(self.config.tasks.task_spawn_prob)
        if spawn_count == 0:
            return
        if not self.pickup_cells:
            return
        if self.has_explicit_delivery_cells and not self.delivery_cells:
            return

        for _ in range(spawn_count):
            if self.has_explicit_delivery_cells:
                pickup = random.choice(self.pickup_cells)
                delivery = random.choice(self.delivery_cells)
                if pickup == delivery:
                    if len(self.delivery_cells) == 1:
                        continue
                    retry_budget = 5
                    while pickup == delivery and retry_budget > 0:
                        delivery = random.choice(self.delivery_cells)
                        retry_budget -= 1
                    if pickup == delivery:
                        continue
            else:
                if len(self.pickup_cells) < 2:
                    return
                pickup, delivery = random.sample(self.pickup_cells, 2)
            if pickup == delivery:
                continue

            task = Task(task_id=self.total_tasks_generated,
                        pickup=pickup,
                        delivery=delivery,
                        created_time=self.current_time)
            self.tasks.append(task)
            self.total_tasks_generated += 1
            self.logger.info("[T=%d] Spawned %s", self.current_time, task)

    def _assign_tasks_sharp(self) -> None:
        pending_tasks = [
            task for task in self.tasks
            if task.status == "pending" and (self.allow_task_reassign or task.locked_agent is None)
        ]
        if not pending_tasks:
            return

        # Track remaining task ids separately so we can remove them in O(1) without
        # mutating hashable Task instances (their attributes change during planning).
        task_lookup = {task.task_id: task for task in pending_tasks}
        remaining_task_ids = set(task_lookup.keys())

        while remaining_task_ids:
            # Keep nearest-task ties deterministic and aligned with task ID order.
            current_candidates = [task_lookup[task_id] for task_id in sorted(remaining_task_ids)]
            best = self._pick_best_candidate_sharp(current_candidates)

            if best is None:
                break

            agent = self.agents[best["agent_id"]]
            task = best["task"]
            self.logger.info("[T=%d] Assign agent %d -> task %d (cost=%d)",
                             self.current_time, agent.agent_id, task.task_id, best["cost"])
            self._commit_plan(agent, task, best["plan"])
            task.status = "in_progress"
            task.assigned_agent = agent.agent_id
            task.pickup_done = False
            task.pickup_time = None
            self._apply_instant_progress(agent, task)
            remaining_task_ids.discard(task.task_id)

    def _assign_tasks_adaptive_sharp(self) -> None:
        pending_tasks = [
            task for task in self.tasks
            if task.status == "pending" and (self.allow_task_reassign or task.locked_agent is None)
        ]
        if not pending_tasks:
            return

        task_lookup = {task.task_id: task for task in pending_tasks}
        remaining_task_ids = set(task_lookup.keys())

        while remaining_task_ids:
            # Keep nearest-task ties deterministic and aligned with task ID order.
            current_candidates = [task_lookup[task_id] for task_id in sorted(remaining_task_ids)]
            best = self._pick_best_candidate_adaptive_sharp(current_candidates)

            if best is None:
                break

            agent = self.agents[best["agent_id"]]
            task = best["task"]
            chosen_haven = best["chosen_haven"]
            self.logger.info(
                "[T=%d] Assign agent %d -> task %d (cost=%d, haven=%s)",
                self.current_time,
                agent.agent_id,
                task.task_id,
                best["cost"],
                chosen_haven,
            )
            self._commit_plan(agent, task, best["plan"])
            self._set_agent_haven(agent, chosen_haven)
            task.status = "in_progress"
            task.assigned_agent = agent.agent_id
            task.pickup_done = False
            task.pickup_time = None
            self._apply_instant_progress(agent, task)
            remaining_task_ids.discard(task.task_id)

    def _pick_best_candidate_sharp(self, pending_tasks: List[Task]) -> Optional[Dict[str, object]]:
        """
        Pick the best (agent, task) assignment using the greedy SHARP heuristic.

        Strategy: select the nearest pickup task for each idle agent, then run SIPP
        only for that (agent, task) pair to confirm feasibility.
        """
        best_candidate: Optional[Dict[str, object]] = None
        best_pickup_dist = float('inf')

        for agent in self.agents:
            if not agent.is_available():
                continue

            # Find nearest task by pickup distance
            nearest_task: Optional[Task] = None
            nearest_dist = float('inf')

            for task in pending_tasks:
                dist = self._grid_distance(agent.pos, task.pickup)
                if dist is None:
                    continue
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest_task = task

            if nearest_task is None:
                continue

            # Optimization: once we have a feasible candidate, any agent whose nearest pickup is
            # strictly farther cannot beat the current best under SHARP's selection rule.
            if nearest_dist > best_pickup_dist:
                continue

            planner = self._get_agent_planner(agent)
            plan = self._plan_task_for_agent(agent, nearest_task, planner)
            if plan is None:
                continue

            cost = plan[-1][0] - self.current_time

            # Select the agent-task pair with shortest pickup distance
            # Tiebreak by agent_id, then task_id (matching original behavior)
            if (nearest_dist < best_pickup_dist or
                (nearest_dist == best_pickup_dist and best_candidate is not None and
                 agent.agent_id < best_candidate["agent_id"]) or
                (nearest_dist == best_pickup_dist and best_candidate is not None and
                 agent.agent_id == best_candidate["agent_id"] and
                 nearest_task.task_id < best_candidate["task_id"])):
                best_pickup_dist = nearest_dist
                best_candidate = {
                    "agent_id": agent.agent_id,
                    "task_id": nearest_task.task_id,
                    "task": nearest_task,
                    "plan": plan,
                    "cost": cost
                }

        return best_candidate

    def _pick_best_candidate_adaptive_sharp(self, pending_tasks: List[Task]) -> Optional[Dict[str, object]]:
        """Greedy SHARP assignment with dynamic haven selection (adaptive-sharp)."""
        best_candidate: Optional[Dict[str, object]] = None
        best_pickup_dist = float("inf")

        for agent in self.agents:
            if not agent.is_available():
                continue

            nearest_task: Optional[Task] = None
            nearest_dist = float("inf")
            for task in pending_tasks:
                dist = self._grid_distance(agent.pos, task.pickup)
                if dist is None:
                    continue
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest_task = task

            if nearest_task is None:
                continue

            if nearest_dist > best_pickup_dist:
                continue

            planner = self._get_agent_planner(agent)
            planned = self._plan_task_for_agent_adaptive_sharp(agent, nearest_task, planner)
            if planned is None:
                continue

            plan = planned["plan"]
            chosen_haven = planned["chosen_haven"]
            cost = plan[-1][0] - self.current_time

            if (nearest_dist < best_pickup_dist or
                (nearest_dist == best_pickup_dist and best_candidate is not None and
                 agent.agent_id < best_candidate["agent_id"]) or
                (nearest_dist == best_pickup_dist and best_candidate is not None and
                 agent.agent_id == best_candidate["agent_id"] and
                 nearest_task.task_id < best_candidate["task_id"])):
                best_pickup_dist = nearest_dist
                best_candidate = {
                    "agent_id": agent.agent_id,
                    "task_id": nearest_task.task_id,
                    "task": nearest_task,
                    "plan": plan,
                    "cost": cost,
                    "chosen_haven": chosen_haven,
                }

        return best_candidate

    def _get_agent_planner(self, agent: Agent) -> Union[SIPPPlanner, CppSIPPPlanner]:
        """Return (and cache) the SIPP planner for the given agent."""
        planner = self._agent_planners.get(agent.agent_id)
        if planner is None:
            blocked = self._agent_blocked_cells.get(agent.agent_id)
            if blocked is None:
                blocked = set(self.obstacles)
                if self.algo in {"adaptive-sharp", "adaptive-sharp-cpp"}:
                    for haven_pos, owner in self.haven_owner.items():
                        if owner != agent.agent_id:
                            blocked.add(haven_pos)
                elif self.start_policy == "exclusive":
                    for s_pos in self.assigned_start_positions:
                        if s_pos != agent.start_pos:
                            blocked.add(s_pos)
                self._agent_blocked_cells[agent.agent_id] = blocked
            planner_cls = CppSIPPPlanner if self.algo in {"sharp-cpp", "adaptive-sharp-cpp"} else SIPPPlanner
            planner = planner_cls(
                self.reservations,
                blocked,
                self.max_time,
                self.sipp_relative_horizon,
                self.width,
                self.height,
                self.planner_stats,
                self._sipp_interval_cache,
            )
            self._agent_planners[agent.agent_id] = planner
        return planner

    # ------------------------------------------------------------------ #
    # Token Passing (TP) implementation
    # ------------------------------------------------------------------ #
    def _assign_tasks_tp(self) -> bool:
        """Delegate TP assignment to the external engine."""
        return self.tp_engine.assign_tasks()

    # ------------------------------------------------------------------ #
    # PIBT implementation
    # ------------------------------------------------------------------ #
    def _pibt_assign_task(self, agent: Agent, task: Task) -> None:
        agent.current_task = task.task_id
        agent.state = "busy"
        agent.returning_to_start = False
        task.status = "in_progress"
        task.assigned_agent = agent.agent_id
        task.pickup_done = False
        task.pickup_time = None
        self._apply_instant_progress(agent, task)
        self._mark_progress(self.current_time)

    def _assign_tasks_pibt(self) -> None:
        """Delegate PIBT assignment to the external engine."""
        self.pibt_algorithm.assign_tasks()

    def _plan_task_for_agent(self,
                             agent: Agent,
                             task: Task,
                             planner: SIPPPlanner) -> Optional[List[Tuple[int, Position]]]:
        waypoints = [task.pickup, task.delivery, agent.haven_pos]
        phases = ["pickup", "delivery", "return"]
        combined: List[Tuple[int, Position]] = []
        current_pos = agent.pos
        current_time = self.current_time

        for waypoint, phase in zip(waypoints, phases):
            segment = planner.plan(agent.agent_id, current_pos, current_time, waypoint)
            if segment is None:
                self._record_sipp_failure(agent, current_pos, waypoint, phase, planner)
                return None
            if combined:
                segment = segment[1:]
            combined.extend(segment)
            current_pos = waypoint
            current_time = combined[-1][0]

        end_time = combined[-1][0]
        for dt in range(1, self.config.agents.window_size + 1):
            combined.append((end_time + dt, agent.haven_pos))

        if self._plan_has_conflicts(agent.agent_id, combined):
            return None

        return combined

    def _is_haven_candidate_available(self, agent_id: int, pos: Position) -> bool:
        if pos in self.obstacles:
            return False
        if pos in self.pickup_cells or pos in self.delivery_cells:
            return False
        owner = self.haven_owner.get(pos)
        if owner is not None and owner != agent_id:
            return False

        # Avoid claiming a cell that appears in other agents' existing reservations.
        pos_reservations = self.reservations._by_pos.get(pos, {})
        for time_step, reserved_owner in pos_reservations.items():
            if time_step >= self.current_time and reserved_owner != agent_id:
                return False

        # Haven must have at least one neighbor outside Havens (and not an obstacle).
        if not any(
            neighbor not in self.obstacles and neighbor not in self.haven_owner
            for neighbor in self._grid_neighbors(pos)
        ):
            return False

        return True

    def _choose_adaptive_haven(self, agent: Agent, task: Task) -> Optional[Position]:
        field = self._distance_cache.get(task.delivery)
        if field is None:
            field = self._build_distance_field(task.delivery)
            self._distance_cache[task.delivery] = field
        best: Optional[Position] = None
        best_dist = float("inf")
        for candidate in self.start_cells:
            if not self._is_haven_candidate_available(agent.agent_id, candidate):
                continue
            dist = field.get(candidate)
            if dist is None:
                continue
            if dist < best_dist or (dist == best_dist and best is not None and candidate < best):
                best_dist = dist
                best = candidate
        if best is None:
            self.haven_choice_failures += 1
        return best

    def _plan_task_for_agent_adaptive_sharp(self,
                                            agent: Agent,
                                            task: Task,
                                            planner: SIPPPlanner) -> Optional[Dict[str, object]]:
        chosen_haven = self._choose_adaptive_haven(agent, task)
        if chosen_haven is None:
            return None

        waypoints = [task.pickup, task.delivery, chosen_haven]
        phases = ["pickup", "delivery", "return"]
        combined: List[Tuple[int, Position]] = []
        current_pos = agent.pos
        current_time = self.current_time

        for waypoint, phase in zip(waypoints, phases):
            segment = planner.plan(agent.agent_id, current_pos, current_time, waypoint)
            if segment is None:
                self._record_sipp_failure(agent, current_pos, waypoint, phase, planner)
                return None
            if combined:
                segment = segment[1:]
            combined.extend(segment)
            current_pos = waypoint
            current_time = combined[-1][0]

        end_time = combined[-1][0]
        for dt in range(1, self.config.agents.window_size + 1):
            combined.append((end_time + dt, chosen_haven))

        if self._plan_has_conflicts(agent.agent_id, combined):
            return None

        return {"plan": combined, "chosen_haven": chosen_haven}

    def _commit_plan(self, agent: Agent, task: Task, plan: List[Tuple[int, Position]]) -> None:
        self.reservations.release(agent.agent_id, self.current_time + 1)
        agent.plan = {time: pos for time, pos in agent.plan.items() if time <= self.current_time}
        future_entries = [(time, pos) for time, pos in plan if time > self.current_time]
        agent.plan.update({time: pos for time, pos in future_entries})
        self.reservations.reserve(agent.agent_id, future_entries)
        agent.current_task = task.task_id
        agent.state = "busy"
        agent.returning_to_start = False
        if not self.allow_task_reassign and task.locked_agent is None:
            task.locked_agent = agent.agent_id
        elif not self.allow_task_reassign and task.locked_agent != agent.agent_id:
            raise RuntimeError(f"Task {task.task_id} already locked to agent {task.locked_agent}, cannot assign to {agent.agent_id}")

        # Update last_plan_time for optimization
        if plan:
            agent.last_plan_time = plan[-1][0]

        self._mark_progress(self.current_time)
        self.logger.debug("Committed plan for agent %d on task %d (%d entries, future=%d)",
                          agent.agent_id, task.task_id, len(plan), len(future_entries))
        if len(future_entries) == 0:
            self.logger.warning("Agent %d has no future entries for task %d at time %d!",
                                agent.agent_id, task.task_id, self.current_time)

    def _apply_instant_progress(self, agent: Agent, task: Task) -> None:
        """Handle pickup/delivery that should occur immediately at assignment time."""
        if task.status == "in_progress" and not task.pickup_done and agent.pos == task.pickup:
            task.pickup_done = True
            task.pickup_time = self.current_time
            agent.tp_load_task = True
            self._mark_progress(self.current_time)
            self.logger.info("[T=%d] Agent %d picked task %d (instant)",
                             self.current_time, agent.agent_id, task.task_id)

        if task.status == "in_progress" and task.pickup_done and agent.pos == task.delivery:
            task.status = "completed"
            task.completion_time = self.current_time
            agent.state = "idle"
            agent.current_task = None
            agent.returning_to_start = (self.algo in {"sharp", "sharp-cpp", "adaptive-sharp", "adaptive-sharp-cpp"})
            agent.tp_load_task = False
            self._mark_progress(self.current_time)
            self.logger.info("[T=%d] Agent %d completed task %d (instant)",
                             self.current_time, agent.agent_id, task.task_id)

    # ------------------------------------------------------------------ #
    # Execution and status updates
    # ------------------------------------------------------------------ #
    def _execute_moves_sharp(self) -> None:
        next_time = self.current_time + 1
        for agent in self.agents:
            next_pos = agent.plan.get(next_time, agent.pos)
            prev_pos = agent.pos
            if next_pos != prev_pos and agent.current_task is not None:
                self.logger.debug("[T=%d] Agent %d moving from %s to %s (task=%d)",
                                  self.current_time, agent.agent_id, prev_pos, next_pos, agent.current_task)
            if next_pos != prev_pos:
                self.agent_moving_timesteps[agent.agent_id] += 1
            agent.pos = next_pos
            self.total_distance[agent.agent_id] += _manhattan(prev_pos, next_pos)

        self._process_pending_haven_releases()
        self._record_state(next_time, include_tasks=False)
        self._check_for_incidents(next_time)

    def _execute_moves_tp(self) -> None:
        """Delegate TP move execution to the external engine."""
        self.tp_engine.execute_moves()

    def _execute_moves_pibt(self) -> None:
        """Delegate PIBT move execution to the external engine."""
        self.pibt_algorithm.execute_moves()

    def _assign_tasks_pibttp(self) -> None:
        """Assign tasks using PIBTTP algorithm with temporary priorities."""
        if self.pibttp_engine is None:
            if self.graph_analyzer is None:
                raise RuntimeError("Graph analyzer not initialized for PIBTTP")
            self.pibttp_engine = PIBTTPDecisionEngine(
                self.width,self.height, set(self.obstacles), self.graph_analyzer
            )

        unassigned_tasks = [task for task in self.tasks if task.status == "pending"]
        goals: Dict[int, Position] = {}

        for agent in self.agents:
            agent.pibttp_in_tree = self.graph_analyzer.get_tree_for_cell(agent.pos)
            
            task = self._task_by_id(agent.current_task) if agent.current_task is not None else None
            if task is not None:
                # Correctly set goal based on task status
                if not task.pickup_done:
                    goals[agent.agent_id] = task.pickup
                else:
                    goals[agent.agent_id] = task.delivery
                
                agent_tree_id = agent.pibttp_in_tree
                goal_tree_id = self.graph_analyzer.get_tree_for_cell(goals[agent.agent_id])
                
                # Assumption A3: Agents in trees have higher priority if their destination is NOT in the same tree.
                # This allows them to exit the tree, pushing incoming agents (normal priority) aside.
                agent.pibttp_temporary_priority = (
                    agent_tree_id is not None and agent_tree_id != goal_tree_id
                )
                continue

            agent.pibt_target_task = None
            agent.state = "idle"
            agent.pibttp_temporary_priority = False

            if not unassigned_tasks:
                # Idle agent with no tasks available
                # Per paper: agents without tasks should be in Main Area (V_M)
                # If in tree, set goal to connecting node to trigger exit
                agent_tree_id = agent.pibttp_in_tree
                if agent_tree_id is not None:
                    tree = self.graph_analyzer.get_tree_structure(agent_tree_id)
                    connect = tree.connecting_node
                    # If already at the connecting node, step toward a start position deeper in main area
                    if agent.pos == connect:
                        goals[agent.agent_id] = agent.start_pos
                    else:
                        goals[agent.agent_id] = connect
                    # Give a temporary boost so tree occupants clear out before others enter.
                    agent.pibttp_temporary_priority = True
                else:
                    # If sitting on a connecting node (main area side), move further into main area.
                    if self.graph_analyzer and agent.pos in self.graph_analyzer.connecting_nodes.values():
                        goals[agent.agent_id] = agent.start_pos
                        agent.pibttp_temporary_priority = True
                    else:
                        goals[agent.agent_id] = agent.pos
                continue

            self._pibt_random.shuffle(unassigned_tasks)
            best_task: Optional[Task] = None
            best_dist = float("inf")
            assigned_now = False

            for candidate in list(unassigned_tasks):
                dist = self._grid_distance(agent.pos, candidate.pickup)
                if dist is None:
                    continue
                if dist == 0:
                    self._pibt_assign_task(agent, candidate)
                    unassigned_tasks.remove(candidate)
                    goals[agent.agent_id] = candidate.delivery
                    assigned_now = True
                    break
                if dist < best_dist:
                    best_dist = dist
                    best_task = candidate

            if assigned_now:
                continue

            if best_task is not None:
                agent.pibt_target_task = best_task.task_id
                goals[agent.agent_id] = best_task.pickup
            else:
                # Idle agent with no suitable tasks (all tasks unreachable)
                # Same logic: exit tree if inside
                agent_tree_id = agent.pibttp_in_tree
                if agent_tree_id is not None:
                    tree = self.graph_analyzer.get_tree_structure(agent_tree_id)
                    goals[agent.agent_id] = tree.connecting_node
                else:
                    goals[agent.agent_id] = agent.pos

        self._pibttp_current_goals = goals
        
        def pibttp_priority(idx: int) -> Tuple[int, float, float]:
            agent = self.agents[idx]
            goal = goals.get(agent.agent_id, agent.pos)
            current_tree_id = agent.pibttp_in_tree
            goal_tree_id = self.graph_analyzer.get_tree_for_cell(goal) if self.graph_analyzer else None

            # Priority Hierarchy per paper Algorithm 1:
            # - If agent is in a tree but its destination is outside that tree: 1 + ε_i (temporary priority)
            # - Otherwise: -f_i(v_i(t)) + ε_i (normal priority)
            # We map to tuple (category, value, epsilon) for sorting.

            if current_tree_id is not None and current_tree_id != goal_tree_id:
                # Temporary priority: exiting/wrong-tree
                return (2, 1.0, agent.pibttp_epsilon)

            # Normal priority (category 1) when agent has a goal; idle main-area agents drop to category 0.
            dist = self._grid_distance(agent.pos, goal) or 0
            if agent.current_task is not None or agent.pibt_target_task is not None or current_tree_id is not None:
                return (1, -float(dist), agent.pibttp_epsilon)

            # Truly idle in main area
            return (0, 0.0, agent.pibttp_epsilon)
        
        order = sorted([agent.agent_id for agent in self.agents], key=pibttp_priority, reverse=True)
        priorities = {agent.agent_id: pibttp_priority(agent.agent_id) for agent in self.agents}

        next_positions = self.pibttp_engine.decide(
            self.agents, order, goals, self._pibt_random, self._grid_distance, priorities=priorities
        )
        self._pibttp_next_positions = next_positions

        next_time = self.current_time + 1
        for agent in self.agents:
            self.reservations.release(agent.agent_id, next_time)
            agent.plan = {time: pos for time, pos in agent.plan.items() if time <= self.current_time}
            next_pos = next_positions.get(agent.agent_id, agent.pos)
            agent.plan[next_time] = next_pos
            self.reservations.reserve(agent.agent_id, [(next_time, next_pos)])
            agent.last_plan_time = max(agent.last_plan_time, next_time)

    def _execute_moves_pibttp(self) -> None:
        self._execute_moves_sharp()
        for agent in self.agents:
            goal = self._pibttp_current_goals.get(agent.agent_id, agent.pos)
            agent.pibt_elapsed = 0 if agent.pos == goal else agent.pibt_elapsed + 1

        for agent in self.agents:
            if agent.current_task is None and agent.pibt_target_task is not None:
                task = self._task_by_id(agent.pibt_target_task)
                if task is not None and task.status == "pending" and agent.pos == task.pickup:
                    self._pibt_assign_task(agent, task)
                    self._pibttp_current_goals[agent.agent_id] = task.delivery
                    agent.pibt_target_task = None
        self._pibttp_next_positions.clear()


    def _assign_tasks_pibttp_ta(self) -> None:
        """Assign tasks using PIBTTP-TA algorithm."""
        if self.pibttp_ta_engine is None:
            if self.graph_analyzer is None:
                raise RuntimeError("Graph analyzer not initialized for PIBTTP-TA")
            self.pibttp_ta_engine = PIBTTPTADecisionEngine(
                self.width, self.height, set(self.obstacles), self.graph_analyzer
            )

        unassigned_tasks = [task for task in self.tasks if task.status == "pending"]
        goals: Dict[int, Position] = {}

        for agent in self.agents:
            agent.pibttp_in_tree = self.graph_analyzer.get_tree_for_cell(agent.pos)
            
            task = self._task_by_id(agent.current_task) if agent.current_task is not None else None
            if task is not None:
                if not task.pickup_done:
                    goals[agent.agent_id] = task.pickup
                else:
                    goals[agent.agent_id] = task.delivery
                continue

            agent.pibt_target_task = None
            agent.state = "idle"

            if not unassigned_tasks:
                # Idle agent with no tasks available
                agent_tree_id = agent.pibttp_in_tree
                if agent_tree_id is not None:
                    tree = self.graph_analyzer.get_tree_structure(agent_tree_id)
                    connect = tree.connecting_node
                    if agent.pos == connect:
                        goals[agent.agent_id] = agent.start_pos
                    else:
                        goals[agent.agent_id] = connect
                    # CRITICAL: Set temporary priority so idle agents clear trees
                    # This prevents them being pushed around by lower priority agents
                    agent.pibttp_temporary_priority = True
                else:
                    # If sitting on a connecting node (main area side), move further into main area
                    if self.graph_analyzer and agent.pos in self.graph_analyzer.connecting_nodes.values():
                        goals[agent.agent_id] = agent.start_pos
                        agent.pibttp_temporary_priority = True
                    else:
                        goals[agent.agent_id] = agent.pos
                continue

            self._pibt_random.shuffle(unassigned_tasks)
            best_task: Optional[Task] = None
            best_dist = float("inf")
            assigned_now = False

            for candidate in list(unassigned_tasks):
                dist = self._grid_distance(agent.pos, candidate.pickup)
                if dist is None:
                    continue
                if dist == 0:
                    self._pibt_assign_task(agent, candidate)
                    unassigned_tasks.remove(candidate)
                    goals[agent.agent_id] = candidate.delivery
                    assigned_now = True
                    break
                if dist < best_dist:
                    best_dist = dist
                    best_task = candidate

            if assigned_now:
                continue

            if best_task is not None:
                agent.pibt_target_task = best_task.task_id
                goals[agent.agent_id] = best_task.pickup
            else:
                agent_tree_id = agent.pibttp_in_tree
                if agent_tree_id is not None:
                    tree = self.graph_analyzer.get_tree_structure(agent_tree_id)
                    goals[agent.agent_id] = tree.connecting_node
                else:
                    # If idling on a connecting node in main area, step away to start to avoid blocking
                    if self.graph_analyzer and agent.pos in self.graph_analyzer.connecting_nodes.values():
                        goals[agent.agent_id] = agent.start_pos
                        agent.pibttp_temporary_priority = True
                    else:
                        goals[agent.agent_id] = agent.pos

        self._pibttp_current_goals = goals

        def pibttp_ta_priority_for_agent(agent_id: int) -> Tuple[int, float, float]:
            agent_lookup = {a.agent_id: a for a in self.agents}
            agent = agent_lookup[agent_id]
            goal = goals.get(agent_id, agent.pos)

            current_tree_id = agent.pibttp_in_tree
            goal_tree_id = self.graph_analyzer.get_tree_for_cell(goal)
            in_tas = agent_id in self.pibttp_ta_engine.tas_agents

            # Map priorities to sortable tuple (category, value, epsilon)
            # Category 2: exiting tree -> 1 + epsilon
            # Category 1: in TAS -> epsilon
            # Category 0: normal -> -f + epsilon
            if current_tree_id is not None and current_tree_id != goal_tree_id:
                return (2, 1.0, agent.pibttp_epsilon)
            if current_tree_id is not None and in_tas:
                return (1, 0.0, agent.pibttp_epsilon)
            if agent.current_task is None:
                # Idle agents stay lowest priority unless exiting tree
                dist_idle = self._grid_distance(agent.pos, goal) or 0
                return (-1, -float(dist_idle), agent.pibttp_epsilon)

            dist = self._grid_distance(agent.pos, goal)
            if dist is None:
                dist = 0
            return (0, -float(dist), agent.pibttp_epsilon)

        def _pibttp_ta_priority_key(agent_id: int) -> Tuple[int, float, float, int]:
            cat, val, eps = pibttp_ta_priority_for_agent(agent_id)
            return (cat, val, eps, -agent_id)  # stable tie-breaker by agent id

        # Log TAS/reservation state when present to aid debugging
        if self.pibttp_ta_engine.tas_agents or self.pibttp_ta_engine.reserved_nodes:
            tas_info = []
            for aid in sorted(self.pibttp_ta_engine.tas_agents):
                agent = next(a for a in self.agents if a.agent_id == aid)
                tas_info.append({
                    "agent": aid,
                    "pos": agent.pos,
                    "goal": goals.get(aid, agent.pos),
                    "tree": agent.pibttp_in_tree,
                })
            reserved_info = {pos: sorted(list(owners)) for pos, owners in self.pibttp_ta_engine.reserved_nodes.items()}
            self.logger.info("[T=%d] TAS agents=%s Reserved=%s", self.current_time, tas_info, reserved_info)

        order = sorted([agent.agent_id for agent in self.agents], key=_pibttp_ta_priority_key, reverse=True)
        priorities = {agent.agent_id: pibttp_ta_priority_for_agent(agent.agent_id) for agent in self.agents}

        next_positions = self.pibttp_ta_engine.decide(
            self.agents, order, goals, self._pibt_random, self._grid_distance, priorities=priorities
        )
        self._pibttp_next_positions = next_positions

        # Debug: highlight agents with tasks that chose to wait
        for agent in self.agents:
            if agent.current_task is None:
                continue
            nxt = next_positions.get(agent.agent_id, agent.pos)
            if nxt == agent.pos:
                goal = goals.get(agent.agent_id, agent.pos)
                dist = self._grid_distance(agent.pos, goal)
                self.logger.info(
                    "[T=%d] PIBTTP-TA wait: agent=%d pos=%s goal=%s dist=%s",
                    self.current_time,
                    agent.agent_id,
                    agent.pos,
                    goal,
                    dist,
                )

        next_time = self.current_time + 1
        for agent in self.agents:
            self.reservations.release(agent.agent_id, next_time)
            agent.plan = {time: pos for time, pos in agent.plan.items() if time <= self.current_time}
            next_pos = next_positions.get(agent.agent_id, agent.pos)
            agent.plan[next_time] = next_pos
            self.reservations.reserve(agent.agent_id, [(next_time, next_pos)])
            agent.last_plan_time = max(agent.last_plan_time, next_time)

    def _execute_moves_pibttp_ta(self) -> None:
        self._execute_moves_sharp()
        for agent in self.agents:
            goal = self._pibttp_current_goals.get(agent.agent_id, agent.pos)
            agent.pibt_elapsed = 0 if agent.pos == goal else agent.pibt_elapsed + 1

        for agent in self.agents:
            if agent.current_task is None and agent.pibt_target_task is not None:
                task = self._task_by_id(agent.pibt_target_task)
                if task is not None and task.status == "pending" and agent.pos == task.pickup:
                    self._pibt_assign_task(agent, task)
                    self._pibttp_current_goals[agent.agent_id] = task.delivery
                    agent.pibt_target_task = None
        self._pibttp_next_positions.clear()


    def _assign_tasks_pibt_swap(self) -> None:
        """Assign tasks using PIBT-Swap algorithm."""
        if self.pibt_swap_engine is None:
            if self.graph_analyzer is None:
                raise RuntimeError("Graph analyzer not initialized for PIBT-Swap")
            self.pibt_swap_engine = PIBTSwapDecisionEngine(
                self.width, self.height, set(self.obstacles), self.graph_analyzer
            )

        unassigned_tasks = [task for task in self.tasks if task.status == "pending"]
        goals: Dict[int, Position] = {}
        task_info: Dict[int, Tuple[Position, Position]] = {}

        for agent in self.agents:
            task = self._task_by_id(agent.current_task) if agent.current_task is not None else None
            if task is not None:
                # PIBT-swap uses "first subgoal" concept: pickup if not done, delivery if pickup done
                if task.pickup_done:
                    goals[agent.agent_id] = task.delivery
                else:
                    goals[agent.agent_id] = task.pickup
                task_info[agent.agent_id] = (task.pickup, task.delivery)
                continue

            agent.pibt_target_task = None
            agent.state = "idle"

            if not unassigned_tasks:
                goals[agent.agent_id] = agent.pos
                continue

            self._pibt_random.shuffle(unassigned_tasks)
            best_task: Optional[Task] = None
            best_dist = float("inf")
            assigned_now = False

            for candidate in list(unassigned_tasks):
                dist = self._grid_distance(agent.pos, candidate.pickup)
                if dist is None:
                    continue
                if dist == 0:
                    self._pibt_assign_task(agent, candidate)
                    unassigned_tasks.remove(candidate)
                    # IMPORTANT: Use pickup as goal since pickup_done is set on NEXT timestep (in _execute_moves)
                    # not immediately. Agent needs to reach pickup first, then pickup_done becomes True.
                    goals[agent.agent_id] = candidate.pickup
                    task_info[agent.agent_id] = (candidate.pickup, candidate.delivery)
                    assigned_now = True
                    break
                if dist < best_dist:
                    best_dist = dist
                    best_task = candidate

            if assigned_now:
                continue

            if best_task is not None:
                agent.pibt_target_task = best_task.task_id
                goals[agent.agent_id] = best_task.pickup
            else:
                goals[agent.agent_id] = agent.pos

        self._pibt_current_goals = goals

        # Sort agents by PIBT priority only (pibt_elapsed + tiebreaker).
        order = sorted(
            [agent.agent_id for agent in self.agents],
            key=lambda idx: (
                -(self.agents[idx].pibt_elapsed + self.agents[idx].pibt_tiebreaker)
            ),
        )

        next_positions = self.pibt_swap_engine.decide(
            self.agents, order, goals, self._pibt_random, self._grid_distance, task_info
        )
        self._pibt_next_positions = next_positions

        next_time = self.current_time + 1
        for agent in self.agents:
            self.reservations.release(agent.agent_id, next_time)
            agent.plan = {time: pos for time, pos in agent.plan.items() if time <= self.current_time}
            next_pos = next_positions.get(agent.agent_id, agent.pos)
            agent.plan[next_time] = next_pos
            self.reservations.reserve(agent.agent_id, [(next_time, next_pos)])
            agent.last_plan_time = max(agent.last_plan_time, next_time)

    def _execute_moves_pibt_swap(self) -> None:
        self._execute_moves_sharp()
        next_time = self.current_time + 1
        for agent in self.agents:
            goal = self._pibt_current_goals.get(agent.agent_id, agent.pos)
            # During swap tasks, priorities must keep increasing (no reset),
            # so the target/initiator retain inversion until completion.
            if agent.swap_task_id is not None:
                agent.pibt_elapsed += 1
            else:
                if agent.pos == goal:
                    agent.pibt_elapsed = 0
                else:
                    agent.pibt_elapsed += 1

        for agent in self.agents:
            if agent.current_task is None and agent.pibt_target_task is not None:
                task = self._task_by_id(agent.pibt_target_task)
                if task is not None and task.status == "pending" and agent.pos == task.pickup:
                    self._pibt_assign_task(agent, task)
                    self._pibt_current_goals[agent.agent_id] = task.delivery
                    agent.pibt_target_task = None

        self._pibt_next_positions.clear()


    def _log_stall_snapshot(self) -> None:
        """Emit detailed state used to diagnose stalls."""
        pending = [
            {
                "id": task.task_id,
                "pickup": task.pickup,
                "delivery": task.delivery,
                "assigned": task.assigned_agent,
                "pickup_done": task.pickup_done,
            }
            for task in self.tasks
            if task.status != "completed"
        ]
        agent_states = []
        for agent in self.agents:
            if self.algo in ["pibt", "pibt-swap"]:
                goal = self._pibt_current_goals.get(agent.agent_id, agent.pos)
            else:
                goal = self._pibttp_current_goals.get(agent.agent_id, agent.pos)
            agent_states.append({
                "id": agent.agent_id,
                "pos": agent.pos,
                "goal": goal,
                "task": agent.current_task,
                "target_task": agent.pibt_target_task,
                "tree": agent.pibttp_in_tree,
                "tas": (self.pibttp_ta_engine is not None and agent.agent_id in self.pibttp_ta_engine.tas_agents),
            })
        reserved_info = {}
        if self.pibttp_ta_engine is not None:
            reserved_info = {pos: sorted(list(owners)) for pos, owners in self.pibttp_ta_engine.reserved_nodes.items()}
        self.logger.info(
            "[T=%d] Stall snapshot: pending_tasks=%s agents=%s reserved=%s",
            self.current_time,
            pending,
            agent_states,
            reserved_info,
        )

    def _log_active_tasks(self) -> None:
        """Log positions/goals of agents with active tasks (PIBTTP/PIBTTP-TA)."""
        active = []
        for agent in self.agents:
            if agent.current_task is None:
                continue
            goal = self._pibttp_current_goals.get(agent.agent_id, agent.pos)
            task = self._task_by_id(agent.current_task)
            active.append({
                "id": agent.agent_id,
                "pos": agent.pos,
                "goal": goal,
                "task": agent.current_task,
                "pickup_done": bool(task.pickup_done) if task else None,
            })
        if active:
            self.logger.info("[T=%d] Active tasks: %s", self.current_time, active)


    def _update_agent_states(self) -> None:
        next_time = self.current_time + 1
        for agent in self.agents:
            if agent.current_task is not None:
                task = self._task_by_id(agent.current_task)
                if task is None:
                    self.logger.warning("[T=%d] Agent %d has current_task=%d but task not found!",
                                        self.current_time, agent.agent_id, agent.current_task)
                    agent.current_task = None
                    agent.state = "idle"
                    agent.returning_to_start = True
                else:
                    if task.status == "in_progress" and not task.pickup_done and agent.pos == task.pickup:
                        task.pickup_done = True
                        task.pickup_time = next_time
                        agent.tp_load_task = True
                        self._mark_progress(next_time)
                        self.logger.info("[T=%d] Agent %d picked task %d",
                                         self.current_time, agent.agent_id, task.task_id)
                    if task.status == "in_progress" and task.pickup_done and agent.pos == task.delivery:
                        task.status = "completed"
                        task.completion_time = next_time
                        agent.state = "idle"
                        agent.current_task = None
                        agent.tp_load_task = False
                        agent.returning_to_start = (self.algo in {"sharp", "sharp-cpp", "adaptive-sharp", "adaptive-sharp-cpp"})
                        if self.algo in {"pibttp", "pibttp-ta"}:
                            agent.pibttp_epsilon = random.random()
                        self._mark_progress(next_time)
                        self.logger.info("[T=%d] Agent %d completed task %d",
                                         self.current_time, agent.agent_id, task.task_id)

            if agent.state == "idle" and agent.returning_to_start:
                home_pos = agent.haven_pos if self.algo in {"sharp", "sharp-cpp", "adaptive-sharp", "adaptive-sharp-cpp"} else agent.start_pos
                if agent.pos == home_pos:
                    agent.returning_to_start = False

    def _update_agent_utilization_metrics(self) -> None:
        for agent in self.agents:
            agent_id = agent.agent_id
            self.agent_total_timesteps[agent_id] += 1
            if agent.current_task is not None or agent.returning_to_start:
                self.agent_active_timesteps[agent_id] += 1

    def _finalize_completed_tasks(self) -> None:
        completed_now = [task for task in self.tasks if task.status == "completed"]
        for task in completed_now:
            self.tasks.remove(task)
            self.completed_tasks.append(task)

    def _ensure_start_waits(self) -> None:
        if self.algo not in {"sharp", "sharp-cpp", "adaptive-sharp", "adaptive-sharp-cpp"}:
            return
        target_time = self.current_time + self.config.agents.window_size
        for agent in self.agents:
            if agent.current_task is not None:
                continue

            # Use cached last_plan_time instead of computing max every time
            last_reserved = max(agent.last_plan_time, self.current_time)
            if last_reserved >= target_time:
                continue

            entries: List[Tuple[int, Position]] = []
            pos = agent.haven_pos
            for time_cursor in range(last_reserved + 1, target_time + 1):
                agent.plan[time_cursor] = pos
                entries.append((time_cursor, pos))

            if entries:
                self.reservations.reserve(agent.agent_id, entries)
                agent.last_plan_time = target_time

    # ------------------------------------------------------------------ #
    # Helpers and summary
    # ------------------------------------------------------------------ #
    def _mark_progress(self, time_step: int) -> None:
        self._last_progress_time = max(self._last_progress_time, time_step)

    def _record_sipp_failure(self,
                             agent: Agent,
                             start: Position,
                             goal: Position,
                             phase: str,
                             planner: SIPPPlanner) -> None:
        reason = getattr(planner, "last_failure_reason", None) or "unknown"
        context = getattr(planner, "last_failure_context", None) or {}
        event = {
            "time": self.current_time,
            "agent_id": agent.agent_id,
            "phase": phase,
            "start": start,
            "goal": goal,
            "reason": reason,
        }
        for key, value in context.items():
            if key not in event:
                event[key] = value
        if len(self.sipp_failure_events) < 20:
            self.sipp_failure_events.append(event)
        self.logger.debug("[T=%d] SIPP failed for agent %d (%s -> %s, phase=%s, reason=%s)",
                          self.current_time, agent.agent_id, start, goal, phase, reason)

    def _plan_has_conflicts(self, agent_id: int, plan: List[Tuple[int, Position]]) -> bool:
        """Check if plan conflicts with existing reservations using reservation table."""
        # Check vertex conflicts
        for time, pos in plan:
            if time <= self.current_time:
                continue
            owner = self.reservations.owner(time, pos)
            if owner is not None and owner != agent_id:
                return True

        # Check edge conflicts (swap)
        for idx in range(1, len(plan)):
            time_prev, pos_prev = plan[idx - 1]
            time_cur, pos_cur = plan[idx]
            if time_prev <= self.current_time or time_cur <= self.current_time:
                continue

            # Check if another agent is doing the opposite move
            owner_at_prev_cur = self.reservations.owner(time_prev, pos_cur)
            owner_at_cur_prev = self.reservations.owner(time_cur, pos_prev)

            if (owner_at_prev_cur is not None and
                owner_at_cur_prev is not None and
                owner_at_prev_cur == owner_at_cur_prev and
                owner_at_prev_cur != agent_id):
                return True

        return False

    def _grid_neighbors(self, pos: Position) -> List[Position]:
        # Use pre-computed cache
        cached = self._neighbor_cache.get(pos)
        if cached is not None:
            return cached

        x, y = pos
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        result: List[Position] = []
        for nx, ny in candidates:
            if 0 <= nx < self.width and 0 <= ny < self.height:
                if (nx, ny) not in self.obstacles:
                    result.append((nx, ny))

        self._neighbor_cache[pos] = result
        return result

    def _grid_distance(self, start: Position, goal: Position) -> Optional[int]:
        if start == goal:
            return 0

        # Fetch or build the single-source distance field rooted at `start`
        field = self._distance_cache.get(start)
        if field is None:
            field = self._build_distance_field(start)
            self._distance_cache[start] = field

        return field.get(goal)

    def _build_distance_field(self, origin: Position) -> Dict[Position, int]:
        """Compute BFS distances from `origin` to all reachable cells."""
        queue = collections.deque([origin])
        distances: Dict[Position, int] = {origin: 0}
        while queue:
            current = queue.popleft()
            cur_dist = distances[current]
            for neighbor in self._grid_neighbors(current):
                if neighbor in distances:
                    continue
                distances[neighbor] = cur_dist + 1
                queue.append(neighbor)
        return distances

    def _build_distance_field_restricted(self, origin: Position, allowed: set[Position]) -> Dict[Position, int]:
        """Compute BFS distances from `origin` within an induced subgraph."""
        queue = collections.deque([origin])
        distances: Dict[Position, int] = {origin: 0}
        while queue:
            current = queue.popleft()
            cur_dist = distances[current]
            for neighbor in self._grid_neighbors(current):
                if neighbor not in allowed or neighbor in distances:
                    continue
                distances[neighbor] = cur_dist + 1
                queue.append(neighbor)
        return distances

    def _compute_core_diameter(self) -> int:
        """Compute diam(G[F]) where F excludes haven candidates (S cells)."""
        haven_candidates = set(self.start_cells)
        core_cells = {
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in self.obstacles and (x, y) not in haven_candidates
        }
        if not core_cells:
            return 0

        total = len(core_cells)
        diameter = 0
        disconnected = False
        for cell in core_cells:
            distances = self._build_distance_field_restricted(cell, core_cells)
            if len(distances) < total:
                disconnected = True
            local_max = max(distances.values())
            if local_max > diameter:
                diameter = local_max
        if disconnected:
            sample = next(iter(core_cells))
            reachable = len(self._build_distance_field_restricted(sample, core_cells))
            self.logger.warning(
                "Core graph G[F] is disconnected; diameter computed over reachable component (size %d of %d)",
                reachable,
                total,
            )
        return diameter

    def _compute_graph_diameter(self) -> int:
        """Compute graph diameter over free cells (ignoring reservations)."""
        free_cells = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in self.obstacles
        ]
        if not free_cells:
            return 0

        total = len(free_cells)
        diameter = 0
        disconnected = False
        for cell in free_cells:
            distances = self._build_distance_field(cell)
            if len(distances) < total:
                disconnected = True
            local_max = max(distances.values())
            if local_max > diameter:
                diameter = local_max
        if disconnected:
            self.logger.warning(
                "Map graph is disconnected; diameter computed over reachable component (size %d of %d)",
                len(self._build_distance_field(free_cells[0])),
                total,
            )
        return diameter

    def _record_state(self, time_step: int, include_tasks: bool = True) -> None:
        snapshot = {agent.agent_id: agent.pos for agent in self.agents}
        self.agent_positions_history[time_step] = snapshot
        frame = {
            "t": time_step,
            "positions": dict(snapshot),
            "tasks": self._collect_task_snapshot() if include_tasks else [],
        }
        self.state_history.append(frame)

    def _collect_task_snapshot(self) -> List[Dict[str, object]]:
        tasks_snapshot: List[Dict[str, object]] = []
        for task in self.tasks:
            tasks_snapshot.append({
                "id": task.task_id,
                "pickup": task.pickup,
                "delivery": task.delivery,
                "status": task.status,
                "assigned_agent": task.assigned_agent,
                "pickup_done": task.pickup_done,
                "delivery_done": task.status == "completed",
            })
        return tasks_snapshot

    def _refresh_last_state_tasks(self) -> None:
        if not self.state_history:
            return
        self.state_history[-1]["tasks"] = self._collect_task_snapshot()

    def _check_for_incidents(self, time_step: int) -> None:
        positions = self.agent_positions_history.get(time_step)
        if positions is None:
            return

        occupancy: Dict[Position, List[int]] = collections.defaultdict(list)
        for agent_id, pos in positions.items():
            occupancy[pos].append(agent_id)
        for pos, agents_at_pos in occupancy.items():
            if len(agents_at_pos) > 1:
                self.vertex_collisions.append((time_step, pos, tuple(sorted(agents_at_pos))))

        if time_step == 0:
            return

        prev_positions = self.agent_positions_history.get(time_step - 1)
        if not prev_positions:
            return

        seen_pairs = set()
        for agent_id, prev_pos in prev_positions.items():
            current_pos = positions[agent_id]
            if _manhattan(prev_pos, current_pos) > 1:
                self.teleportations.append((time_step, agent_id, prev_pos, current_pos))

        agent_ids = sorted(positions.keys())
        for idx, agent_a in enumerate(agent_ids):
            for agent_b in agent_ids[idx + 1:]:
                prev_a = prev_positions[agent_a]
                prev_b = prev_positions[agent_b]
                cur_a = positions[agent_a]
                cur_b = positions[agent_b]
                if prev_a == cur_b and prev_b == cur_a:
                    pair = tuple(sorted((agent_a, agent_b)))
                    if (time_step, pair) not in seen_pairs:
                        self.edge_collisions.append((time_step, pair, prev_a, prev_b))
                        seen_pairs.add((time_step, pair))

    def _task_by_id(self, task_id: int) -> Optional[Task]:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        for task in self.completed_tasks:
            if task.task_id == task_id:
                return task
        return None

    def _all_tasks_completed(self) -> bool:
        if self.use_preloaded_tasks:
            if self._preloaded_cursor < len(self.preloaded_schedule):
                return False
        else:
            if self.current_time <= self.config.tasks.max_generation_time:
                return False
        if self.tasks:
            return False
        return all(agent.current_task is None for agent in self.agents)

    def _compute_task_metrics(self) -> Dict[str, Dict[str, object]]:
        completed = [task for task in self.completed_tasks if task.completion_time is not None]
        response_times = [
            task.pickup_time - task.created_time
            for task in completed
            if task.pickup_time is not None
        ]
        service_times = [
            task.completion_time - task.created_time
            for task in completed
            if task.completion_time is not None
        ]

        def summarize(values: List[int]) -> Dict[str, object]:
            if not values:
                return {"count": 0, "avg": 0.0, "min": None, "max": None}
            total = sum(values)
            return {
                "count": len(values),
                "avg": float(total) / len(values),
                "min": min(values),
                "max": max(values),
            }

        return {
            "response_time": summarize(response_times),
            "service_time": summarize(service_times),
        }

    def _compute_agent_utilization_summary(self) -> Dict[str, object]:
        per_agent: Dict[int, Dict[str, float]] = {}
        total_active_pct = 0.0
        total_moving_pct = 0.0

        agent_count = len(self.agents)
        for agent in self.agents:
            agent_id = agent.agent_id
            total_steps = self.agent_total_timesteps.get(agent_id, 0)
            active_steps = self.agent_active_timesteps.get(agent_id, 0)
            moving_steps = self.agent_moving_timesteps.get(agent_id, 0)
            active_pct = (active_steps / total_steps * 100.0) if total_steps else 0.0
            moving_pct = (moving_steps / total_steps * 100.0) if total_steps else 0.0
            per_agent[agent_id] = {
                "total_steps": total_steps,
                "active_steps": active_steps,
                "moving_steps": moving_steps,
                "active_pct": active_pct,
                "moving_pct": moving_pct,
            }
            total_active_pct += active_pct
            total_moving_pct += moving_pct

        avg_active = total_active_pct / agent_count if agent_count else 0.0
        avg_moving = total_moving_pct / agent_count if agent_count else 0.0
        return {
            "avg_active": avg_active,
            "avg_moving": avg_moving,
            "per_agent": per_agent,
        }

    def _finalize_results(self, timeout_reached: bool = False, stall_detected: bool = False) -> None:
        pending_tasks = len(self.tasks)
        self._stall_detected = self._stall_detected or stall_detected
        self.success = (
            self._all_tasks_completed() and
            not self.vertex_collisions and
            not self.edge_collisions and
            not self.teleportations and
            pending_tasks == 0 and
            not timeout_reached and
            not self._stall_detected
        )

        task_metrics = self._compute_task_metrics()
        agent_metrics = self._compute_agent_utilization_summary()

        if timeout_reached:
            self.logger.warning("Simulation terminated due to wall-clock timeout (%.2f seconds)",
                                self.config.simulation.max_simulation_time)
        if self._stall_detected:
            limit = self.config.simulation.stall_timeout_steps
            self.logger.warning("Simulation terminated due to stall timeout (%s timesteps without progress)",
                                limit if limit is not None else "unknown")

        self._log_summary(task_metrics, agent_metrics)
        self._write_metrics(task_metrics, agent_metrics)
        if self.picture_path:
            self._save_picture()
        if self.animation_path:
            self._create_animation()

    def _log_summary(self,
                     task_metrics: Dict[str, Dict[str, object]],
                     agent_metrics: Dict[str, object]) -> None:
        makespan = max((task.completion_time or 0) for task in self.completed_tasks) if self.completed_tasks else None
        self.logger.info("==== Simulation Summary ====")
        self.logger.info("Timesteps simulated: %d", self.current_time)
        self.logger.info("Tasks generated: %d", self.total_tasks_generated)
        self.logger.info("Tasks completed: %d", len(self.completed_tasks))
        self.logger.info("Makespan: %s", makespan if makespan is not None else "-")
        self.logger.info("Computation time: %.3f seconds", self.computation_time)

        total_distance = sum(self.total_distance.values())
        self.logger.info("Total distance travelled: %d", total_distance)
        planner_calls = self.planner_stats.get("planner_calls", 0)
        planner_nodes = self.planner_stats.get("nodes_expanded", 0)
        planner_failures = self.planner_stats.get("planner_failures", 0)
        self.logger.info("SIPP planner calls: %d", planner_calls)
        self.logger.info("SIPP nodes expanded: %d", planner_nodes)
        self.logger.info("SIPP failed plans (None results): %d", planner_failures)
        failure_breakdown = self.planner_stats.get("planner_failure_by_reason", {})
        if isinstance(failure_breakdown, dict) and failure_breakdown:
            breakdown_str = ", ".join(f"{reason}={count}" for reason, count in failure_breakdown.items())
            self.logger.info("SIPP failure reasons: %s", breakdown_str)
        if self.sipp_failure_events:
            preview = self.sipp_failure_events[:5]
            for event in preview:
                self.logger.info(
                    "  SIPP failure sample: t=%d agent=%d phase=%s %s->%s reason=%s",
                    event.get("time", -1),
                    event.get("agent_id", -1),
                    event.get("phase"),
                    event.get("start"),
                    event.get("goal"),
                    event.get("reason"),
                )

        vertex_count = len(self.vertex_collisions)
        edge_count = len(self.edge_collisions)
        teleport_count = len(self.teleportations)
        self.logger.info("Vertex collisions: %d", vertex_count)
        self.logger.info("Edge collisions: %d", edge_count)
        self.logger.info("Teleportations: %d", teleport_count)

        if self.tasks:
            remaining = ", ".join(str(task.task_id) for task in self.tasks)
            self.logger.info("Pending tasks: %s", remaining)
        else:
            self.logger.info("Pending tasks: none")

        if vertex_count > 0:
            preview = self.vertex_collisions[:5]
            self.logger.warning("Vertex collision details (first %d): %s", len(preview), preview)
        if edge_count > 0:
            preview = self.edge_collisions[:5]
            self.logger.warning("Edge collision details (first %d): %s", len(preview), preview)
        if teleport_count > 0:
            preview = self.teleportations[:5]
            self.logger.warning("Teleportation details (first %d): %s", len(preview), preview)

        response_stats = task_metrics["response_time"]
        if response_stats["count"]:
            self.logger.info("Response time: avg=%.2f, min=%d, max=%d (n=%d)",
                             response_stats["avg"],
                             response_stats["min"],
                             response_stats["max"],
                             response_stats["count"])
        else:
            self.logger.info("Response time: no completed pickups")

        service_stats = task_metrics["service_time"]
        if service_stats["count"]:
            self.logger.info("Service time: avg=%.2f, min=%d, max=%d (n=%d)",
                             service_stats["avg"],
                             service_stats["min"],
                             service_stats["max"],
                             service_stats["count"])
        else:
            self.logger.info("Service time: no completed deliveries")

        self.logger.info("Agent utilization (avg active=%.2f%%, avg moving=%.2f%%)",
                         agent_metrics["avg_active"], agent_metrics["avg_moving"])
        for agent_id in sorted(agent_metrics["per_agent"].keys()):
            stats = agent_metrics["per_agent"][agent_id]
            self.logger.info(
                "  Agent %d: total=%d, active=%d (%.2f%%), moving=%d (%.2f%%)",
                agent_id,
                stats["total_steps"],
                stats["active_steps"],
                stats["active_pct"],
                stats["moving_steps"],
                stats["moving_pct"],
            )

        status = "SUCCESS" if self.success else "FAILED"
        banner = "✓" if self.success else "✗"
        self.logger.info("=" * 60)
        self.logger.info("  %s SIMULATION %s - Makespan: %s", banner, status,
                         makespan if makespan is not None else "-")
        self.logger.info("=" * 60)

    def _write_metrics(self,
                       task_metrics: Dict[str, Dict[str, object]],
                       agent_metrics: Dict[str, object]) -> None:
        if not self.metrics_path:
            return
        makespan = max((task.completion_time or 0) for task in self.completed_tasks) if self.completed_tasks else None
        metrics = {
            "timesteps": self.current_time,
            "makespan": makespan,
            "tasks_generated": self.total_tasks_generated,
            "tasks_completed": len(self.completed_tasks),
            "vertex_collisions": len(self.vertex_collisions),
            "edge_collisions": len(self.edge_collisions),
            "teleportations": len(self.teleportations),
            "total_distance": sum(self.total_distance.values()),
            "distance_per_agent": dict(self.total_distance),
            "success": self.success,
            "stall_detected": self._stall_detected,
            "computation_time_seconds": self.computation_time,
            "planner": {
                "planner_calls": self.planner_stats.get("planner_calls", 0),
                "nodes_expanded": self.planner_stats.get("nodes_expanded", 0),
                "failures": self.planner_stats.get("planner_failures", 0),
                "failure_by_reason": self.planner_stats.get("planner_failure_by_reason", {}),
                "failure_samples": self.sipp_failure_events,
            },
            "response_time": task_metrics["response_time"],
            "service_time": task_metrics["service_time"],
            "agent_utilization": {
                "avg_active": agent_metrics["avg_active"],
                "avg_moving": agent_metrics["avg_moving"],
                "per_agent": {str(agent_id): data for agent_id, data in agent_metrics["per_agent"].items()},
            },
        }
        try:
            with open(self.metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
            self.logger.info("Wrote metrics to %s", self.metrics_path)
        except OSError as exc:
            self.logger.error("Failed to write metrics: %s", exc)

    def _interpolate_states(self, state1: Dict, state2: Dict, num_frames: int) -> List[Dict]:
        """Generate interpolated frames between two states"""
        if num_frames <= 0:
            return []

        interpolated_states = []
        for i in range(1, num_frames + 1):
            ratio = i / (num_frames + 1)

            # Create interpolated state
            interp_state = {
                "t": state1["t"] + ratio,
                "positions": {},
                "tasks": state2["tasks"]  # Inherit tasks from the next state
            }

            # Interpolate agent positions
            for agent_id in state1["positions"]:
                if agent_id not in state2["positions"]:
                    continue

                pos1 = state1["positions"][agent_id]
                pos2 = state2["positions"][agent_id]

                if pos1 == pos2:
                    # No movement, keep the same position
                    interp_state["positions"][agent_id] = pos1
                else:
                    # Linear interpolation between positions
                    interp_x = pos1[0] + (pos2[0] - pos1[0]) * ratio
                    interp_y = pos1[1] + (pos2[1] - pos1[1]) * ratio
                    interp_state["positions"][agent_id] = (interp_x, interp_y)

            interpolated_states.append(interp_state)

        return interpolated_states

    def _background_colors(self) -> List[str]:
        """Return background colors for [O, S, P, obstacle, D]."""
        pickup_color = "#d0d0d0"  # 淡い灰色
        delivery_color = "#d0d0d0"  # 淡い灰色
        return [
            "#ffffff",  # Open
            "#ffd4a3",  # Start (S) - 淡いオレンジ
            pickup_color,  # Pickup (P)
            "#000000",  # Obstacles (R/X)
            delivery_color if self.has_explicit_delivery_cells else pickup_color,  # Delivery (D)
        ]

    def _save_picture(self) -> None:
        background = self._build_background_matrix()
        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import ListedColormap
            import numpy as np
        except ImportError:
            self.logger.error("matplotlib is required to save pictures but is not installed.")
            return

        fig, ax = plt.subplots(figsize=(max(6, self.width / 4), max(6, self.height / 4)))
        cmap = ListedColormap(self._background_colors())
        ax.imshow(background, origin="lower", cmap=cmap, vmin=0, vmax=4)
        ax.set_xlim(-0.5, self.width - 0.5)
        ax.set_ylim(-0.5, self.height - 0.5)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticks(np.arange(-0.5, self.width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.height, 1), minor=True)
        ax.grid(which="minor", color="black", linewidth=0.3, alpha=0.4)
        ax.tick_params(axis="both", which="minor", length=0)

        output_path = Path(self.picture_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(pad=0.1)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        self.logger.info("Map picture saved to %s", output_path)

    def _create_animation(self) -> None:
        base_frames = [state for state in self.state_history if state["t"] <= self.animation_max_steps]
        if not base_frames:
            self.logger.warning("No frames available for animation output.")
            return
        try:
            import matplotlib.pyplot as plt
            from matplotlib import animation
            from matplotlib import patches
            from matplotlib.colors import ListedColormap
            import numpy as np
        except ImportError:
            self.logger.error("matplotlib is required to create animation but is not installed.")
            return

        # Generate interpolated frames if requested
        interpolation_frames = self.config.output.interpolation_frames
        if interpolation_frames > 0:
            self.logger.info(f"Generating interpolated frames (interpolation_frames={interpolation_frames})...")
            frames = []
            for i in range(len(base_frames)):
                frames.append(base_frames[i])
                if i < len(base_frames) - 1:
                    interp_frames = self._interpolate_states(
                        base_frames[i],
                        base_frames[i + 1],
                        interpolation_frames
                    )
                    frames.extend(interp_frames)
            self.logger.info(f"Total frames after interpolation: {len(frames)} (original: {len(base_frames)})")
        else:
            frames = base_frames

        fig, ax = plt.subplots(figsize=(max(6, self.width / 4), max(6, self.height / 4)))
        background = self._build_background_matrix()

        cmap = ListedColormap(self._background_colors())
        ax.imshow(background, origin="lower", cmap=cmap, vmin=0, vmax=4)
        ax.set_xlim(-0.5, self.width - 0.5)
        ax.set_ylim(-0.5, self.height - 0.5)
        ax.invert_yaxis()  # Flip y-axis so that y=0 is at the top
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticks(np.arange(-0.5, self.width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.height, 1), minor=True)
        ax.grid(which="minor", color="black", linewidth=0.3, alpha=0.4)
        ax.tick_params(axis="both", which="minor", length=0)
        ax.set_title("SHARP Simulation")

        agent_ids = sorted(agent.agent_id for agent in self.agents)
        cmap = plt.get_cmap("tab20")
        colors = [cmap(i % cmap.N) for i in range(len(agent_ids))]
        scatter = ax.scatter([], [], s=120, edgecolors="black", zorder=5)
        texts = [ax.text(0, 0, "", color="black", fontsize=8, ha="center", va="center", zorder=6) for _ in agent_ids]
        time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, color="black", fontsize=10,
                            bbox=dict(facecolor="white", alpha=0.6))
        agent_color_map = {agent_id: colors[idx] for idx, agent_id in enumerate(agent_ids)}
        task_patches: List[patches.Patch] = []
        status_colors = {
            "pending": "#9e9e9e",
            "in_progress": "#ff9800",
            "completed": "#4caf50",
        }

        def init():
            scatter.set_offsets(np.empty((0, 2)))
            scatter.set_facecolors([])
            for text in texts:
                text.set_visible(False)
            time_text.set_text("")
            for patch in task_patches:
                patch.remove()
            task_patches.clear()
            return [scatter, time_text, *texts, *task_patches]

        def update(frame):
            positions = frame["positions"]
            coords = []
            active_colors = []
            for patch in task_patches:
                patch.remove()
            task_patches.clear()
            for text in texts:
                text.set_visible(False)

            for idx, agent_id in enumerate(agent_ids):
                pos = positions.get(agent_id)
                if pos is None:
                    continue
                coords.append(pos)
                active_colors.append(colors[idx])
                x, y = pos
                texts[idx].set_position((x, y))
                texts[idx].set_text(str(agent_id))
                texts[idx].set_visible(True)
            if coords:
                scatter.set_offsets(coords)
            else:
                scatter.set_offsets(np.empty((0, 2)))
            if active_colors:
                scatter.set_facecolors(active_colors)
            else:
                scatter.set_facecolors([])

            for task in frame.get("tasks", []):
                status = task.get("status", "pending")
                fill_color = status_colors.get(status, "#2196f3")
                assigned_agent = task.get("assigned_agent")
                border_color = agent_color_map.get(assigned_agent, "black")
                linewidth = 2 if assigned_agent is not None else 1

                pickup = task.get("pickup")
                delivery = task.get("delivery")
                pickup_done = bool(task.get("pickup_done"))
                delivery_done = bool(task.get("delivery_done"))

                if pickup:
                    px, py = pickup
                    pickup_patch = patches.Circle(
                        (px, py),
                        radius=0.35,
                        facecolor=fill_color,
                        edgecolor=border_color,
                        linewidth=linewidth,
                        alpha=0.4 if pickup_done else 0.9,
                        zorder=4,
                    )
                    ax.add_patch(pickup_patch)
                    task_patches.append(pickup_patch)

                if delivery:
                    dx, dy = delivery
                    delivery_patch = patches.RegularPolygon(
                        (dx, dy),
                        numVertices=4,
                        radius=0.38,
                        orientation=0.0,
                        facecolor=fill_color,
                        edgecolor=border_color,
                        linewidth=linewidth,
                        alpha=0.4 if delivery_done else 0.9,
                        zorder=4,
                    )
                    ax.add_patch(delivery_patch)
                    task_patches.append(delivery_patch)

            time_text.set_text(f"t = {frame['t']:.1f}")
            return [scatter, time_text, *texts, *task_patches]

        # Adjust interval and FPS based on interpolation frames to maintain animation speed
        base_interval = 300  # milliseconds
        base_fps = 5
        if interpolation_frames > 0:
            adjusted_interval = base_interval / (interpolation_frames + 1)
            adjusted_fps = base_fps * (interpolation_frames + 1)
        else:
            adjusted_interval = base_interval
            adjusted_fps = base_fps

        anim = animation.FuncAnimation(fig, update, frames=frames, init_func=init,
                                       interval=adjusted_interval, blit=True, repeat=False)

        save_path = self.animation_path
        try:
            if save_path.lower().endswith(".mp4"):
                if "ffmpeg" in animation.writers.list():
                    writer = animation.writers["ffmpeg"](fps=adjusted_fps)
                    anim.save(save_path, writer=writer, dpi=200)
                else:
                    self.logger.error("FFMpeg writer not available; cannot save mp4 animation.")
            else:
                try:
                    from matplotlib.animation import PillowWriter
                except ImportError:
                    self.logger.error("PillowWriter is required for GIF output.")
                    return
                writer = PillowWriter(fps=adjusted_fps)
                anim.save(save_path, writer=writer, dpi=200)
            self.logger.info("Animation saved to %s", save_path)
        except Exception as exc:  # noqa: BLE001
            self.logger.error("Failed to create animation: %s", exc)
        finally:
            plt.close(fig)

    def _build_background_matrix(self) -> List[List[int]]:
        mapping = {"O": 0, "S": 1, "P": 2, "R": 3, "X": 3, "D": 4}
        matrix: List[List[int]] = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                cell = self.grid[y][x]
                pos = (x, y)
                if cell == "S":
                    if self.use_surplus_starts_as_pickups and pos not in self.assigned_start_positions:
                        row.append(mapping["P"])
                    else:
                        row.append(mapping["S"])
                else:
                    row.append(mapping.get(cell, mapping["O"]))
            matrix.append(row)
        return matrix


def main() -> None:
    args = parse_args()
    config = Config.from_args(args)

    if args.structure:
        default_dir = Path(__file__).resolve().parent / "map_structure"
        structure_dir = Path(args.structure_dir) if args.structure_dir is not None else default_dir
        visualize_map_structure(config.map.grid_map_file, structure_dir)
        return

    if args.picture:
        logger = logging.getLogger("SHARP")
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter(fmt="%(asctime)s [%(levelname)s] %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        simulator = SharpSimulator(config, logger)
        simulator._save_picture()
        return

    logger = setup_logger(config.log.log_dir, config.log.log_level, config)
    simulator = SharpSimulator(config, logger)
    simulator.run()


if __name__ == "__main__":
    main()
