from __future__ import annotations

from typing import Dict, List, Optional, Tuple

if False:  # typing-only imports without runtime dependency
    from main_single import Agent, SharpSimulator, Task
    from main_single import STAAStarPlanner

Position = Tuple[int, int]


class TokenPassingEngine:
    """Token Passing (TP) assignment and movement logic."""

    def __init__(self, simulator: "SharpSimulator", planner_cls: type["STAAStarPlanner"]) -> None:
        self.sim = simulator
        self.planner_cls = planner_cls

    def assign_tasks(self) -> bool:
        """Assign tasks using TP algorithm. Returns False if deadlock detected."""
        sim = self.sim
        if not sim._tp_initialized:
            self._initialize_structures()

        self._extend_conflict_table(sim.current_time)
        for agent in sim.agents:
            sim.tp_conflict_table[sim.current_time][agent.pos] = agent.agent_id

        unassigned_tasks = [task for task in sim.tasks if task.status == "pending"]
        blocked_deliveries = {task.delivery for task in unassigned_tasks}

        for agent in sim.agents:
            token = sim.tp_token[agent.agent_id]
            if len(token) == 0:
                token.append(agent.pos)
            if len(token) - 1 > sim.current_time:
                continue

            sim.reservations.release(agent.agent_id, sim.current_time + 1)
            agent.plan = {time: pos for time, pos in agent.plan.items() if time <= sim.current_time}

            selected_task = self._select_task(agent, unassigned_tasks)
            if selected_task is not None:
                if not self._assign_task(agent, selected_task):
                    return False
                unassigned_tasks = [task for task in unassigned_tasks if task.task_id != selected_task.task_id]
                blocked_deliveries = {task.delivery for task in unassigned_tasks}
                continue

            if all(task.delivery != agent.pos for task in unassigned_tasks):
                self._append_wait(agent)
            else:
                target = self._select_endpoint(agent, blocked_deliveries)
                if target is None:
                    self._append_wait(agent)
                    continue
                start_time = len(sim.tp_token[agent.agent_id]) - 1
                start_pos = sim.tp_token[agent.agent_id][-1]
                path = self._plan_path(agent.agent_id, start_pos, start_time, target)
                if path is None:
                    sim.logger.error("TP: agent %d failed to find path to endpoint %s", agent.agent_id, target)
                    self._append_wait(agent)
                    continue
                self._append_path(agent, path)

        return True

    def execute_moves(self) -> None:
        sim = self.sim
        next_time = sim.current_time + 1
        for agent in sim.agents:
            token = sim.tp_token.get(agent.agent_id)
            if token is None:
                continue
            while len(token) <= next_time:
                self._append_wait(agent)
        sim._execute_moves_sharp()

    def _initialize_structures(self) -> None:
        sim = self.sim
        sim.tp_token = {agent.agent_id: [agent.pos] for agent in sim.agents}
        sim.tp_conflict_table = [dict()]
        for agent in sim.agents:
            sim.tp_conflict_table[0][agent.pos] = agent.agent_id
        sim._tp_initialized = True

    def _select_task(self, agent: "Agent", unassigned_tasks: List["Task"]) -> Optional["Task"]:
        sim = self.sim
        candidates: List[Tuple[int, "Task"]] = []
        for task in unassigned_tasks:
            if self._pickup_or_delivery_blocked(agent.agent_id, task):
                continue
            dist = sim._grid_distance(agent.pos, task.pickup)
            if dist is None:
                continue
            candidates.append((dist, task))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1].task_id))
        return candidates[0][1]

    def _pickup_or_delivery_blocked(self, agent_id: int, task: "Task") -> bool:
        sim = self.sim
        for other_id, path in sim.tp_token.items():
            if other_id == agent_id or not path:
                continue
            endpoint = path[-1]
            if endpoint == task.pickup or endpoint == task.delivery:
                return True
        return False

    def _assign_task(self, agent: "Agent", task: "Task") -> bool:
        sim = self.sim
        start_time = len(sim.tp_token[agent.agent_id]) - 1
        start_pos = sim.tp_token[agent.agent_id][-1]

        path_pickup = self._plan_path(agent.agent_id, start_pos, start_time, task.pickup)
        if path_pickup is None:
            sim.logger.error(
                "TP: agent %d failed to reach pickup %s (deadlock)", agent.agent_id, task.pickup
            )
            return False
        self._append_path(agent, path_pickup)

        start_time = len(sim.tp_token[agent.agent_id]) - 1
        start_pos = sim.tp_token[agent.agent_id][-1]
        path_delivery = self._plan_path(agent.agent_id, start_pos, start_time, task.delivery)
        if path_delivery is None:
            sim.logger.error(
                "TP: agent %d failed to reach delivery %s (deadlock)", agent.agent_id, task.delivery
            )
            return False
        self._append_path(agent, path_delivery)

        agent.current_task = task.task_id
        agent.state = "busy"
        agent.returning_to_start = False
        task.status = "in_progress"
        task.assigned_agent = agent.agent_id
        task.pickup_time = None
        task.pickup_done = False
        sim._apply_instant_progress(agent, task)
        sim._mark_progress(sim.current_time)
        return True

    def _select_endpoint(self, agent: "Agent", blocked_deliveries: set[Position]) -> Optional[Position]:
        sim = self.sim
        candidate: Optional[Position] = None
        best_cost = float("inf")
        occupied_endpoints = {path[-1]: agent_id for agent_id, path in sim.tp_token.items() if path}
        endpoints = set(sim.start_cells)
        for endpoint in endpoints:
            if endpoint in blocked_deliveries:
                continue
            owner = occupied_endpoints.get(endpoint)
            if owner is not None and owner != agent.agent_id:
                continue
            dist = sim._grid_distance(agent.pos, endpoint)
            if dist is None:
                continue
            if dist < best_cost:
                best_cost = dist
                candidate = endpoint
        return candidate

    def _plan_path(
        self,
        agent_id: int,
        start_pos: Position,
        start_time: int,
        goal_pos: Position,
    ) -> Optional[List[Tuple[int, Position]]]:
        sim = self.sim
        planner = self.planner_cls(
            sim.reservations,
            set(sim.obstacles),
            sim.max_time,
            sim.width,
            sim.height,
            sim.planner_stats,
            sim.tp_conflict_table,
            sim.tp_token,
        )
        return planner.plan(agent_id, start_pos, start_time, goal_pos)

    def _append_path(self, agent: "Agent", path: List[Tuple[int, Position]]) -> None:
        sim = self.sim
        if not path:
            return
        token = sim.tp_token[agent.agent_id]
        new_entries: List[Tuple[int, Position]] = []
        for time, pos in path[1:]:
            expected_time = len(token)
            if time != expected_time:
                raise RuntimeError(f"TP: inconsistent time index (expected {expected_time}, got {time})")
            token.append(pos)
            self._extend_conflict_table(time)
            sim.tp_conflict_table[time][pos] = agent.agent_id
            agent.plan[time] = pos
            new_entries.append((time, pos))
        if new_entries:
            sim.reservations.reserve(agent.agent_id, new_entries)
            agent.last_plan_time = max(agent.last_plan_time, new_entries[-1][0])

    def _append_wait(self, agent: "Agent") -> None:
        sim = self.sim
        token = sim.tp_token[agent.agent_id]
        pos = token[-1]
        next_time = len(token)
        token.append(pos)
        self._extend_conflict_table(next_time)
        sim.tp_conflict_table[next_time][pos] = agent.agent_id
        agent.plan[next_time] = pos
        sim.reservations.reserve(agent.agent_id, [(next_time, pos)])
        agent.last_plan_time = max(agent.last_plan_time, next_time)

    def _extend_conflict_table(self, time_step: int) -> None:
        sim = self.sim
        while len(sim.tp_conflict_table) <= time_step:
            sim.tp_conflict_table.append({})