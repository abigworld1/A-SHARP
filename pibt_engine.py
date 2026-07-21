from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Tuple

if False:  # typing-only imports without runtime dependency
    from main_single import Agent, SharpSimulator

Position = Tuple[int, int]


def _manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class PIBTDecisionEngine:
    """Priority Inheritance with Backtracking decision engine."""

    def __init__(
        self,
        width: int,
        height: int,
        blocked_static: set[Position],
    ) -> None:
        self.width = width
        self.height = height
        self.blocked_static = blocked_static
        self._decisions: Dict[int, Position] = {}
        self._occupied_next: Dict[Position, int] = {}
        self._occupied_now: Dict[Position, int] = {}
        self._goals: Dict[int, Position] = {}
        self._agents_map: Dict[int, "Agent"] = {}
        self._distance_fn: Optional[Callable[[Position, Position], Optional[int]]] = None
        self._rng: Optional[random.Random] = None

    def decide(
        self,
        agents: List["Agent"],
        order: List[int],
        goals: Dict[int, Position],
        rng: random.Random,
        distance_fn: Callable[[Position, Position], Optional[int]],
    ) -> Dict[int, Position]:
        self._decisions = {}
        self._occupied_next = {}
        self._occupied_now = {agent.pos: agent.agent_id for agent in agents}
        self._goals = goals
        self._agents_map = {agent.agent_id: agent for agent in agents}
        self._distance_fn = distance_fn
        self._rng = rng

        for agent_id in order:
            if agent_id not in self._decisions:
                self._func_pibt(agent_id, requesting_agent=None)

        return dict(self._decisions)

    def _func_pibt(self, agent_id: int, requesting_agent: Optional[int]) -> bool:
        agent = self._agents_map[agent_id]
        candidates = self._neighbors(agent.pos)
        candidates.append(agent.pos)
        self._rng.shuffle(candidates)
        candidates.sort(
            key=lambda pos: (
                self._distance_metric(agent_id, pos),
                0 if self._occupied_now.get(pos) is None else 1,
            )
        )

        for nxt in candidates:
            if nxt in self.blocked_static:
                continue
            if nxt in self._occupied_next:
                continue
            if requesting_agent is not None and nxt == self._agents_map[requesting_agent].pos:
                continue

            self._decisions[agent_id] = nxt
            self._occupied_next[nxt] = agent_id

            occupant = self._occupied_now.get(nxt)
            if occupant is not None and occupant != agent_id and occupant not in self._decisions:
                if not self._func_pibt(occupant, requesting_agent=agent_id):
                    self._occupied_next.pop(nxt, None)
                    self._decisions.pop(agent_id, None)
                    continue
            return True

        stay = agent.pos
        if stay in self._occupied_next and self._occupied_next.get(stay) != agent_id:
            return False

        self._decisions[agent_id] = stay
        self._occupied_next[stay] = agent_id
        return False

    def _neighbors(self, pos: Position) -> List[Position]:
        x, y = pos
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        result: List[Position] = []
        for nx, ny in candidates:
            if 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in self.blocked_static:
                result.append((nx, ny))
        return result

    def _distance_metric(self, agent_id: int, pos: Position) -> int:
        goal = self._goals.get(agent_id)
        if goal is None:
            return 0
        if self._distance_fn is None:
            return _manhattan(pos, goal)
        dist = self._distance_fn(pos, goal)
        if dist is None:
            return self.width * self.height
        return dist


class PIBTAlgorithm:
    """Wrapper around PIBT decision logic for main simulation loop."""

    def __init__(self, simulator: "SharpSimulator") -> None:
        self.sim = simulator
        self.decision_engine: Optional[PIBTDecisionEngine] = None

    def assign_tasks(self) -> None:
        sim = self.sim
        if self.decision_engine is None:
            self.decision_engine = PIBTDecisionEngine(sim.width, sim.height, set(sim.obstacles))

        unassigned_tasks = [task for task in sim.tasks if task.status == "pending"]
        goals: Dict[int, Position] = {}

        for agent in sim.agents:
            task = sim._task_by_id(agent.current_task) if agent.current_task is not None else None
            if task is not None:
                goals[agent.agent_id] = task.delivery
                continue

            agent.pibt_target_task = None
            agent.state = "idle"

            if not unassigned_tasks:
                goals[agent.agent_id] = agent.pos
                continue

            sim._pibt_random.shuffle(unassigned_tasks)
            best_task: Optional["Task"] = None
            best_dist = float("inf")
            assigned_now = False

            for candidate in list(unassigned_tasks):
                dist = sim._grid_distance(agent.pos, candidate.pickup)
                if dist is None:
                    continue
                if dist == 0:
                    sim._pibt_assign_task(agent, candidate)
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
                goals[agent.agent_id] = agent.pos

        sim._pibt_current_goals = goals
        order = sorted(
            [agent.agent_id for agent in sim.agents],
            key=lambda idx: (
                0 if sim.agents[idx].current_task is not None else 1,
                -sim.agents[idx].pibt_elapsed,
                -sim.agents[idx].pibt_tiebreaker,
            ),
        )

        next_positions = self.decision_engine.decide(
            sim.agents, order, goals, sim._pibt_random, sim._grid_distance
        )
        sim._pibt_next_positions = next_positions

        next_time = sim.current_time + 1
        for agent in sim.agents:
            sim.reservations.release(agent.agent_id, next_time)
            agent.plan = {time: pos for time, pos in agent.plan.items() if time <= sim.current_time}
            next_pos = next_positions.get(agent.agent_id, agent.pos)
            agent.plan[next_time] = next_pos
            sim.reservations.reserve(agent.agent_id, [(next_time, next_pos)])
            agent.last_plan_time = max(agent.last_plan_time, next_time)

    def execute_moves(self) -> None:
        sim = self.sim
        sim._execute_moves_sharp()
        next_time = sim.current_time + 1
        for agent in sim.agents:
            goal = sim._pibt_current_goals.get(agent.agent_id, agent.pos)
            if agent.pos == goal:
                agent.pibt_elapsed = 0
            else:
                agent.pibt_elapsed += 1

        for agent in sim.agents:
            if agent.current_task is None and agent.pibt_target_task is not None:
                task = sim._task_by_id(agent.pibt_target_task)
                if task is not None and task.status == "pending" and agent.pos == task.pickup:
                    sim._pibt_assign_task(agent, task)
                    sim._pibt_current_goals[agent.agent_id] = task.delivery
                    agent.pibt_target_task = None

        sim._pibt_next_positions.clear()
