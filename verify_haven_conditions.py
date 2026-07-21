#!/usr/bin/env python3
"""
Verify the graph-theoretic Haven structure conditions used in the paper.

We interpret an ASCII grid map as an undirected 4-neighborhood graph G=(V,E):
  - Obstacles: 'R' or 'X' (same as main_single.py)
  - Haven candidates H: cells marked 'S'
  - Free vertices V: all non-obstacle cells
  - Core/task region F: V \\ H

Checks:
  (H1) Core connectivity: G[F] is connected
  (H2) Haven adjacency: for every h in H, N_G(h) ∩ F ≠ ∅
  (T-Outside-Haven) Optional but enabled by default: all P/D endpoints are in F

Exit status:
  0 if all required checks pass for all maps
  1 otherwise
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

Position = Tuple[int, int]

OBSTACLE_CHARS = {"R", "X"}
HAVEN_CHAR = "S"
PICKUP_CHAR = "P"
DELIVERY_CHAR = "D"


@dataclass(frozen=True)
class MapData:
    path: Path
    width: int
    height: int
    obstacles: Set[Position]
    havens: Set[Position]
    pickups: Set[Position]
    deliveries: Set[Position]
    free: Set[Position]  # V

    @property
    def core(self) -> Set[Position]:
        return self.free - self.havens  # F


def _iter_neighbors(pos: Position, width: int, height: int) -> Iterator[Position]:
    x, y = pos
    if x + 1 < width:
        yield (x + 1, y)
    if x - 1 >= 0:
        yield (x - 1, y)
    if y + 1 < height:
        yield (x, y + 1)
    if y - 1 >= 0:
        yield (x, y - 1)


def load_map(path: Path) -> MapData:
    if not path.exists():
        raise FileNotFoundError(f"Map file not found: {path}")
    lines = [line.rstrip("\n") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty map: {path}")
    width = len(lines[0])
    if width == 0:
        raise ValueError(f"Empty first row: {path}")
    for idx, row in enumerate(lines, start=1):
        if len(row) != width:
            raise ValueError(f"Non-rectangular map {path}: row {idx} has length {len(row)} (expected {width})")
    height = len(lines)

    obstacles: Set[Position] = set()
    havens: Set[Position] = set()
    pickups: Set[Position] = set()
    deliveries: Set[Position] = set()
    free: Set[Position] = set()

    for y, row in enumerate(lines):
        for x, ch in enumerate(row):
            pos = (x, y)
            if ch in OBSTACLE_CHARS:
                obstacles.add(pos)
                continue
            free.add(pos)
            if ch == HAVEN_CHAR:
                havens.add(pos)
            elif ch == PICKUP_CHAR:
                pickups.add(pos)
            elif ch == DELIVERY_CHAR:
                deliveries.add(pos)

    return MapData(
        path=path,
        width=width,
        height=height,
        obstacles=obstacles,
        havens=havens,
        pickups=pickups,
        deliveries=deliveries,
        free=free,
    )


def connected_components_core(map_data: MapData) -> List[Set[Position]]:
    core = map_data.core
    if not core:
        return []
    visited: Set[Position] = set()
    components: List[Set[Position]] = []
    for start in core:
        if start in visited:
            continue
        queue = collections.deque([start])
        visited.add(start)
        comp: Set[Position] = {start}
        while queue:
            cur = queue.popleft()
            for nxt in _iter_neighbors(cur, map_data.width, map_data.height):
                if nxt not in core or nxt in visited:
                    continue
                visited.add(nxt)
                comp.add(nxt)
                queue.append(nxt)
        components.append(comp)
    return components


def check_h1(map_data: MapData) -> Tuple[bool, str]:
    core = map_data.core
    if not core:
        return False, "F is empty (no non-haven free cells)"
    components = connected_components_core(map_data)
    if len(components) == 1 and len(components[0]) == len(core):
        return True, "OK"
    sizes = sorted((len(comp) for comp in components), reverse=True)
    return False, f"G[F] is disconnected: {len(components)} components (sizes={sizes})"


def check_h2(map_data: MapData) -> Tuple[bool, str]:
    havens = map_data.havens
    if not havens:
        return False, "H is empty (no haven candidates 'S')"
    core = map_data.core
    bad: List[Position] = []
    for h in sorted(havens, key=lambda p: (p[1], p[0])):
        if not any(n in core for n in _iter_neighbors(h, map_data.width, map_data.height)):
            bad.append(h)
    if not bad:
        return True, "OK"
    sample = ", ".join(str(p) for p in bad[:10])
    suffix = "" if len(bad) <= 10 else f", ... (+{len(bad) - 10} more)"
    return False, f"{len(bad)}/{len(havens)} havens have no neighbor in F (e.g., {sample}{suffix})"


def check_task_outside_haven(map_data: MapData) -> Tuple[bool, str]:
    core = map_data.core
    bad = sorted((map_data.pickups | map_data.deliveries) - core, key=lambda p: (p[1], p[0]))
    if not bad:
        return True, "OK"
    sample = ", ".join(str(p) for p in bad[:10])
    suffix = "" if len(bad) <= 10 else f", ... (+{len(bad) - 10} more)"
    return False, f"{len(bad)} task endpoints are not in F (e.g., {sample}{suffix})"


def compute_diameter(core: Set[Position], width: int, height: int) -> Optional[int]:
    if not core:
        return None
    # Assumes G[core] is connected.
    diameter = 0
    for start in core:
        queue = collections.deque([start])
        dist: Dict[Position, int] = {start: 0}
        while queue:
            cur = queue.popleft()
            for nxt in _iter_neighbors(cur, width, height):
                if nxt not in core or nxt in dist:
                    continue
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
        if len(dist) != len(core):
            return None
        local_max = max(dist.values())
        if local_max > diameter:
            diameter = local_max
    return diameter


def _default_map_paths(script_dir: Path) -> List[Path]:
    map_dir = script_dir / "map"
    if map_dir.is_dir():
        return sorted(map_dir.glob("*.txt"))
    return []


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify (H1)(H2) Haven structure conditions on ASCII grid maps."
    )
    parser.add_argument(
        "maps",
        nargs="*",
        help="Map file paths. If omitted, defaults to map/*.txt next to this script.",
    )
    parser.add_argument(
        "--compute-diameter",
        action="store_true",
        help="Also compute diam(G[F]) and the paper's per-segment horizon diam+1 (requires (H1)).",
    )
    parser.add_argument(
        "--skip-task-outside-haven",
        action="store_true",
        help="Skip checking that pickup/delivery endpoints are outside havens (P/D ⊆ F).",
    )
    return parser.parse_args(argv)


def verify_map(path: Path, *, compute_diam: bool, check_task_outside: bool) -> bool:
    map_data = load_map(path)
    core = map_data.core

    print(f"\n== {map_data.path} ==")
    print(
        f"size={map_data.width}x{map_data.height} |V|={len(map_data.free)} |H|={len(map_data.havens)} "
        f"|F|={len(core)} |O|={len(map_data.obstacles)} P={len(map_data.pickups)} D={len(map_data.deliveries)}"
    )

    ok_all = True

    ok_h1, msg_h1 = check_h1(map_data)
    print(f"(H1) core connectivity: {'PASS' if ok_h1 else 'FAIL'} ({msg_h1})")
    ok_all &= ok_h1

    ok_h2, msg_h2 = check_h2(map_data)
    print(f"(H2) haven adjacency : {'PASS' if ok_h2 else 'FAIL'} ({msg_h2})")
    ok_all &= ok_h2

    if check_task_outside:
        ok_t, msg_t = check_task_outside_haven(map_data)
        print(f"(T-Outside-Haven) P/D ⊆ F: {'PASS' if ok_t else 'FAIL'} ({msg_t})")
        ok_all &= ok_t

    if compute_diam:
        if not ok_h1:
            print("diam(G[F]): skipped (requires (H1))")
        else:
            diameter = compute_diameter(core, map_data.width, map_data.height)
            if diameter is None:
                print("diam(G[F]): unavailable (unexpected disconnection during BFS)")
                ok_all = False
            else:
                print(f"diam(G[F])={diameter}  =>  per-segment T_max = diam+1 = {diameter + 1}")

    return ok_all


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    map_paths: List[Path]
    if args.maps:
        map_paths = [Path(p) for p in args.maps]
    else:
        map_paths = _default_map_paths(script_dir)
    if not map_paths:
        raise SystemExit("No map files provided and no default maps found.")

    ok_all = True
    for path in map_paths:
        ok_all &= verify_map(
            path,
            compute_diam=args.compute_diameter,
            check_task_outside=not args.skip_task_outside_haven,
        )

    print("\nRESULT:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
