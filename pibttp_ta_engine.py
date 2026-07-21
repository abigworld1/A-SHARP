"""
PIBTTP-TA Decision Engine (PIBT with Temporary Priority and Temporary Avoidance).
"""

from __future__ import annotations
import random
from typing import Callable, Dict, List, Optional, Set, Tuple
from pibttp_engine import PIBTTPDecisionEngine

Position = Tuple[int, int]


class PIBTTPTADecisionEngine(PIBTTPDecisionEngine):
    """PIBTTP-TA decision engine."""

    def __init__(self,
                 width: int,
                 height: int,
                 blocked_static: Set[Position],
                 graph_analyzer) -> None:
        super().__init__(width, height, blocked_static, graph_analyzer)
        self.tas_agents: Set[int] = set()
        # R: reserved nodes for agents in TAS (pos -> set(agent_id))
        self.reserved_nodes: Dict[Position, Set[int]] = {}
        # Track which nodes each agent reserved for fast release
        self.agent_reserved: Dict[int, Set[Position]] = {}

    def decide(self,
               agents: List,
               order: List[int],
               goals: Dict[int, Position],
               rng: random.Random,
               distance_fn: Callable[[Position, Position], Optional[int]],
               priorities: Dict[int, Tuple[int, float, float]] = None) -> Dict[int, Position]:
        # Reset decision buffers each timestep
        self._decisions = {}
        self._occupied_next = {}
        self._occupied_now = {agent.pos: agent.agent_id for agent in agents}
        self._goals = goals
        self._agents_map = {agent.agent_id: agent for agent in agents}
        self._distance_fn = distance_fn
        self._rng = rng
        self._priorities = priorities if priorities is not None else {}

        # Ensure TAS state is consistent with current positions/goals
        self._cleanup_tas_state()

        for agent_id in order:
            if agent_id not in self._decisions:
                self._func_pibttp(agent_id, requesting_agent=None, inherited_priority=None)

        return dict(self._decisions)

    def _func_pibttp(self, agent_id: int, requesting_agent: Optional[int], inherited_priority: Optional[Tuple[int, float, float]] = None) -> bool:
        """PIBTTP-TA decision function (Algorithm 2 & 3)."""
        agent = self._agents_map[agent_id]
        goal = self._goals.get(agent_id)
        
        # Priority Inheritance
        my_priority = self._priorities.get(agent_id, (0, 0.0, 0.0))
        effective_priority = my_priority
        if inherited_priority is not None and inherited_priority > my_priority:
            effective_priority = inherited_priority

        # DEBUG LOGGING
        # print(f"DEBUG: Agent {agent_id} (req={requesting_agent}) pos={agent.pos} pri={my_priority} eff={effective_priority}")

        # Get valid neighboring candidates based on PIBTTP-TA constraints
        candidates = self._get_valid_candidates_ta(agent, goal, requesting_agent, inherited_priority=effective_priority)
        
        # DEBUG LOGGING
        # print(f"DEBUG: Agent {agent_id} candidates={candidates}")
        
        # Shuffle for randomization. Only sort by distance for top-level calls;
        # inherited calls keep the random order to help push occupants out of the way.
        self._rng.shuffle(candidates)
        if requesting_agent is None:
            candidates.sort(key=lambda pos: (self._distance_metric(agent_id, pos),
                                             0 if self._occupied_now.get(pos) is None else 1))
        
        for nxt in candidates:
            if nxt in self.blocked_static:
                continue
            if nxt in self._occupied_next:
                continue
            # Prevent swap with requester (physical collision)
            if requesting_agent is not None and nxt == self._agents_map[requesting_agent].pos:
                continue
            
            # Tentatively assign
            self._decisions[agent_id] = nxt
            self._occupied_next[nxt] = agent_id
            
            # Recursive call
            occupant = self._occupied_now.get(nxt)
            if occupant is not None and occupant != agent_id and occupant not in self._decisions:
                if not self._func_pibttp(occupant, requesting_agent=agent_id, inherited_priority=effective_priority):
                    self._occupied_next.pop(nxt, None)
                    # Restore occupant's reservation since they stayed
                    self._occupied_next[nxt] = occupant
                    self._decisions[occupant] = nxt
                    
                    self._decisions.pop(agent_id, None)
                    continue
            
            # Move is valid. Update TAS state (Algorithm 3 Part II)
            self._update_tas_state(agent, goal, nxt)
            return True
        
        # No valid move found. Try to stay (only if not already taken).
        stay = agent.pos
        if stay in self._occupied_next and self._occupied_next.get(stay) != agent_id:
            # Already reserved. Return False but do NOT overwrite reservation.
            # Still assign stay to decisions so we know where the agent is (conceptually).
            pass
        else:
            self._occupied_next[stay] = agent_id

        self._decisions[agent_id] = stay

        # Staying is also a move (to same spot). Update TAS state.
        self._update_tas_state(agent, goal, stay)

        return False

    def _get_valid_candidates_ta(self, agent, goal: Optional[Position], requesting_agent: Optional[int], inherited_priority: Optional[Tuple[int, float, float]] = None) -> List[Position]:
        """Get valid candidates for PIBTTP-TA (Algorithm 3 Part I)."""
        candidates = self._neighbors(agent.pos)
        candidates.append(agent.pos)

        current_tree_id = self.graph_analyzer.get_tree_for_cell(agent.pos)
        goal_tree_id = self.graph_analyzer.get_tree_for_cell(goal) if goal is not None else None

        if current_tree_id is None:
            # In main area: respect Assumption A4 (no entering unrelated trees).
            valid = []
            for pos in candidates:
                pos_tree = self.graph_analyzer.get_tree_for_cell(pos)
                if goal_tree_id is None:
                    # Goal is in main area: do not enter any tree.
                    if pos_tree is not None:
                        continue
                else:
                    # Goal is in a tree: allow main area or that goal tree only.
                    if pos_tree is not None and pos_tree != goal_tree_id:
                        continue
                valid.append(pos)
            return valid if valid else [agent.pos]

        # In Tree
        tree = self.graph_analyzer.get_tree_structure(current_tree_id)
        root = tree.connecting_node
        in_goal_tree = (current_tree_id == goal_tree_id)
        target = goal if in_goal_tree else root

        def on_shortest_path(pos: Position) -> bool:
            # If destination is inside this tree, stay on the path from connecting node to goal.
            if in_goal_tree:
                return tree.is_on_path_between(root, pos, target)
            # If exiting to main, stay on the path from current position to the connecting node.
            return tree.is_on_path_between(agent.pos, pos, root)

        # Inherited (priority inheritance) -> allow avoidance moves (Algorithm 3, Lines 4-5)
        if requesting_agent is not None:
            # Inherited priority: allow avoidance, but exclude reserved/TAS except
            # when the inherited priority corresponds to exiting the tree (>1).
            # Priority format: (category, value, epsilon)
            # Category 2 = Exiting Tree.
            
            valid = []
            # Check if effective priority allows pushing TAS/Reserved (Category >= 2)
            # Note: inherited_priority is the priority of the pusher (or inherited chain).
            # If inherited_priority[0] >= 2, it means the pusher is exiting a tree (or has high priority).
            
            exiting_tree_priority = False
            if inherited_priority is not None and inherited_priority[0] >= 2:
                exiting_tree_priority = True
            
            # Also check own status (though this function is usually called for the pushed agent)
            # But the logic "exiting_tree" in original code was based on current_tree != goal_tree.
            # The paper says: "if p_i > 1" (which corresponds to category 2).
            # So we should use the priority value.
            
            for pos in candidates:
                # TA Waiting Fix: Do NOT exclude waiting (pos == agent.pos)
                # Paper does not exclude v_i(t) from C_i.
                pass

                if pos in self.reserved_nodes and not exiting_tree_priority:
                    owners = self.reserved_nodes[pos]
                    is_owner_only = (agent.agent_id in owners and len(owners) == 1)
                    if not is_owner_only:
                        continue

                occupant_id = self._occupied_now.get(pos)
                if occupant_id is not None and occupant_id in self.tas_agents and occupant_id != requesting_agent:
                    continue

                valid.append(pos)
            return valid if valid else [agent.pos]

        # Not inherited: must stay on shortest path (K). Also respect TAS blocking and reservations.
        valid = []
        in_tas = agent.agent_id in self.tas_agents

        for pos in candidates:
            # Wait is allowed only if current position is on path
            # FIX: If in TAS, allow moving towards target (rejoining the path)
            if in_tas:
                if pos != target and not tree.is_on_path_between(agent.pos, pos, target):
                    continue
            else:
                if pos != target and not on_shortest_path(pos):
                    continue

            # Block nodes occupied by TAS agents (except if it's the agent itself)
            occupant_id = self._occupied_now.get(pos)
            if occupant_id is not None and occupant_id in self.tas_agents and occupant_id != agent.agent_id:
                continue

            # If another agent has reserved this node, skip
            owners = self.reserved_nodes.get(pos)
            if owners and (agent.agent_id not in owners):
                # Allow entering reserved nodes if exiting tree (Priority Category >= 2)
                exiting_tree_priority = False
                if inherited_priority is not None and inherited_priority[0] >= 2:
                    exiting_tree_priority = True
                
                if not exiting_tree_priority:
                    continue

            valid.append(pos)
        return valid if valid else [agent.pos]

    def _update_tas_state(self, agent, goal: Optional[Position], next_pos: Position):
        """Update TAS state and Reservations (Algorithm 3 Part II)."""
        agent_id = agent.agent_id
        current_tree_id = self.graph_analyzer.get_tree_for_cell(agent.pos)
        
        if current_tree_id is None:
            # Not in tree, cannot be in TAS.
            if agent_id in self.tas_agents:
                self._revert_tas(agent_id)
            return

        goal_tree_id = None
        if goal is not None:
            goal_tree_id = self.graph_analyzer.get_tree_for_cell(goal)
            
        in_goal_tree = (current_tree_id == goal_tree_id)
        
        if not in_goal_tree:
            # Exiting tree. Should not be in TAS (Priority > 1).
            if agent_id in self.tas_agents:
                self._revert_tas(agent_id)
            return

        # We are in goal tree.
        tree = self.graph_analyzer.get_tree_structure(current_tree_id)
        root = tree.connecting_node
        target = goal
        
        # Check if next_pos is on shortest path (K)
        # Note: "is on shortest path" usually means strictly on the path.
        # If we stay (next_pos == agent.pos), are we on shortest path?
        # Yes, if we are currently on it.
        
        # "if a_i is in V'_T(d_i) and v_i^* in K_bar"
        # K_bar means NOT on shortest path.
        
        is_on_path = (next_pos == target) or tree.is_on_path_between(root, next_pos, target)
        
        if not is_on_path:
            # Moving OFF shortest path -> enter TAS and reserve the intended node
            if agent_id not in self.tas_agents:
                self.tas_agents.add(agent_id)

            reserved_node = None
            for cand in self._neighbors(agent.pos):
                if cand == target or tree.is_on_path_between(root, cand, target):
                    reserved_node = cand
                    break
            if reserved_node is not None:
                self._reserve_node(reserved_node, agent_id)
        else:
            # On shortest path -> revert TAS state and release reservations
            if agent_id in self.tas_agents:
                self._revert_tas(agent_id)

    def _reserve_node(self, pos: Position, agent_id: int):
        self.reserved_nodes.setdefault(pos, set()).add(agent_id)
        self.agent_reserved.setdefault(agent_id, set()).add(pos)

    def _revert_tas(self, agent_id: int):
        self.tas_agents.discard(agent_id)
        nodes = self.agent_reserved.pop(agent_id, set())
        for pos in nodes:
            owners = self.reserved_nodes.get(pos)
            if owners is None:
                continue
            owners.discard(agent_id)
            if not owners:
                self.reserved_nodes.pop(pos, None)

    def _cleanup_tas_state(self) -> None:
        """Remove TAS/Reservations for agents no longer valid (e.g., left trees)."""
        to_revert = []
        for agent_id in list(self.tas_agents):
            agent = self._agents_map.get(agent_id)
            if agent is None:
                to_revert.append(agent_id)
                continue
            goal = self._goals.get(agent_id)
            goal_tree = self.graph_analyzer.get_tree_for_cell(goal) if goal is not None else None
            current_tree = self.graph_analyzer.get_tree_for_cell(agent.pos)
            if current_tree is None or current_tree != goal_tree:
                to_revert.append(agent_id)

        for aid in to_revert:
            self._revert_tas(aid)
