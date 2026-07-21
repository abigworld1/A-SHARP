"""
PIBTTP Decision Engine for Priority Inheritance with Backtracking and Temporary Priority.
"""

from __future__ import annotations
import random
from typing import Callable, Dict, List, Optional, Set, Tuple

Position = Tuple[int, int]


class PIBTTPDecisionEngine:
    """PIBTTP (Priority Inheritance with Backtracking and Temporary Priority) decision engine."""
    
    def __init__(self,
                 width: int,
                 height: int,
                 blocked_static: Set[Position],
                 graph_analyzer) -> None:  # GraphAnalyzer type
        self.width = width
        self.height = height
        self.blocked_static = blocked_static
        self.graph_analyzer = graph_analyzer
        self._decisions: Dict[int, Position] = {}
        self._occupied_next: Dict[Position, int] = {}
        self._occupied_now: Dict[Position, int] = {}
        self._goals: Dict[int, Position] = {}
        self._agents_map: Dict[int, object] = {}  # Agent objects
        self._distance_fn: Optional[Callable[[Position, Position], Optional[int]]] = None
        self._rng: Optional[random.Random] = None
    
    def decide(self,
               agents: List,  # List[Agent]
               order: List[int],
               goals: Dict[int, Position],
               rng: random.Random,
               distance_fn: Callable[[Position, Position], Optional[int]],
               priorities: Dict[int, Tuple[int, float, float]] = None) -> Dict[int, Position]:
        self._decisions = {}
        self._occupied_next = {}
        self._occupied_now = {agent.pos: agent.agent_id for agent in agents}
        self._goals = goals
        self._agents_map = {agent.agent_id: agent for agent in agents}
        self._distance_fn = distance_fn
        self._rng = rng
        self._priorities = priorities if priorities is not None else {}
        
        for agent_id in order:
            if agent_id not in self._decisions:
                self._func_pibttp(agent_id, requesting_agent=None, inherited_priority=None)
        
        return dict(self._decisions)
    
    def _func_pibttp(self, agent_id: int, requesting_agent: Optional[int], inherited_priority: Optional[Tuple[int, float, float]] = None) -> bool:
        """PIBTTP decision function (Algorithm 1 from paper)."""
        agent = self._agents_map[agent_id]
        goal = self._goals.get(agent_id)
        
        # Priority Inheritance: p_i = max(p_i, p_j)
        my_priority = self._priorities.get(agent_id, (0, 0.0, 0.0))
        effective_priority = my_priority
        if inherited_priority is not None and inherited_priority > my_priority:
            effective_priority = inherited_priority

        # Get valid neighboring candidates based on tree constraints
        candidates = self._get_valid_candidates(agent, goal)
        
        # Shuffle for randomization, then sort by distance metric
        self._rng.shuffle(candidates)
        candidates.sort(key=lambda pos: (self._distance_metric(agent_id, pos),
                                         0 if self._occupied_now.get(pos) is None else 1))
        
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
                if not self._func_pibttp(occupant, requesting_agent=agent_id, inherited_priority=effective_priority):
                    self._occupied_next.pop(nxt, None)
                    # Restore occupant's reservation since they stayed
                    self._occupied_next[nxt] = occupant
                    self._decisions[occupant] = nxt
                    
                    self._decisions.pop(agent_id, None)
                    continue
            return True
        
        # No valid move found. Try to stay only if the cell is still free; otherwise backtrack.
        stay = agent.pos
        # Backtracking fix: Always assign stay, even if reserved (Paper Lines 43-44)
        # "v_i(t+1) <- v_i(t); return invalid"
        # If we return False, we MUST have assigned a position (stay) so the agent exists somewhere.
        # If it overlaps with someone else (reserved), that's a conflict, but the algorithm handles it 
        # by the caller (pusher) failing and un-reserving.
        
        if stay in self._occupied_next and self._occupied_next.get(stay) != agent_id:
            # Already reserved by someone else. We still "stay" conceptually (fail to move),
            # but we can't overwrite the reservation of the higher-priority agent.
            # However, for the recursion to work, we just return False.
            # The caller will see False and undo their move.
            pass
        else:
            self._occupied_next[stay] = agent_id

        self._decisions[agent_id] = stay
        return False
    
    def _get_valid_candidates(self, agent, goal: Optional[Position]) -> List[Position]:
        """Get valid candidate positions based on PIBTTP tree constraints (Assumption A5)."""
        candidates = self._neighbors(agent.pos)
        candidates.append(agent.pos)  # Can wait in place
        
        # Check if agent is in a tree
        current_tree_id = self.graph_analyzer.get_tree_for_cell(agent.pos)
        
        if current_tree_id is not None:
            # Agent is in a tree
            # Assumption A5: Agents in a tree must move ONLY on shortest path to destination
            # This is CRITICAL for PIBTTP's deadlock-freedom proof
            
            tree = self.graph_analyzer.get_tree_structure(current_tree_id)
            root = tree.connecting_node
            
            goal_tree_id = None
            if goal is not None:
                goal_tree_id = self.graph_analyzer.get_tree_for_cell(goal)
            
            # Determine target: goal if in same tree, otherwise root
            if goal_tree_id == current_tree_id:
                target = goal
            else:
                target = root
            
            # K = {v ∈ V_T^k | v is on shortest path to target}
            # We allow movement along the root→target path even if the distance temporarily increases.
            def on_tree_path(pos: Position) -> bool:
                if goal_tree_id == current_tree_id:
                    # Target inside this tree: stay on the path from connecting node to target.
                    return tree.is_on_path_between(root, pos, target)
                # Target outside this tree: stay on the path from current position to the root.
                return tree.is_on_path_between(agent.pos, pos, root)

            valid_candidates = []
            for pos in candidates:
                if pos == agent.pos:
                    # Can always wait (stay)
                    valid_candidates.append(pos)
                    continue
                
                # Check if pos is on shortest path to target
                if pos == target or on_tree_path(pos):
                    valid_candidates.append(pos)
            
            return valid_candidates if valid_candidates else [agent.pos]

        # Agent is in main area
        # If the agent is truly idle on a connecting node, force it to step off.
        if (agent.current_task is None and getattr(agent, "pibt_target_task", None) is None and
                agent.pos in self.graph_analyzer.connecting_nodes.values()):
            candidates = [pos for pos in candidates if pos != agent.pos]
            if not candidates:
                candidates.append(agent.pos)

        # Assumption A4: never enter a tree that does not include the current destination.
        goal_tree_id = self.graph_analyzer.get_tree_for_cell(goal) if goal is not None else None
        valid_candidates = []
        for pos in candidates:
            pos_tree_id = self.graph_analyzer.get_tree_for_cell(pos)
            if goal_tree_id is None:
                # Destination in main area: forbid entering any tree.
                if pos_tree_id is not None:
                    continue
            else:
                # Destination in a tree: allow main area and that tree only.
                if pos_tree_id is not None and pos_tree_id != goal_tree_id:
                    continue
            valid_candidates.append(pos)

        return valid_candidates if valid_candidates else [agent.pos]

    def _is_tree_occupied(self, tree_id: int, exclude_agent_id: int) -> bool:
        """Check if a tree is occupied by any agent other than the excluded one."""
        for agent in self._agents_map.values():
            if agent.agent_id == exclude_agent_id:
                continue
            if self.graph_analyzer.get_tree_for_cell(agent.pos) == tree_id:
                return True
        return False

    def _is_tree_occupied_by_non_idle(self, tree_id: int, exclude_agent_id: int) -> bool:
        """Check if a tree is occupied by a NON-IDLE agent."""
        for agent in self._agents_map.values():
            if agent.agent_id == exclude_agent_id:
                continue
            if self.graph_analyzer.get_tree_for_cell(agent.pos) == tree_id:
                if agent.current_task is not None:
                    return True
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
            # Manhattan distance
            return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
        dist = self._distance_fn(pos, goal)
        if dist is None:
            return self.width * self.height
        return dist
