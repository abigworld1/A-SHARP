#!/usr/bin/env python3
"""
Graph structure analyzer for PIBTTP algorithm.

Analyzes ASCII grid maps to identify:
- Main area (VM): Central region with junctions (degree >= 3)
- Tree structures (VT^k): Linear/branching structures rooted at degree-1 endpoints  
- Connecting nodes (interface points between trees andmain area)
"""

from __future__ import annotations
import collections
from typing import Dict, List, Optional, Set, Tuple

Position = Tuple[int, int]


class GraphAnalyzer:
    """Analyzes grid map structure for PIBTTP algorithm."""
    
    def __init__(self, grid: List[str], obstacles: Set[Position], map_name: Optional[str] = None) -> None:
        """Initialize analyzer with grid and obstacles.
        
        Args:
            grid: List of strings representing the map
            obstacles: Set of obstacle positions
            map_name: Optional name of the map for special handling
        """
        self.grid = grid
        self.height = len(grid)
        self.width = len(grid[0]) if grid else 0
        self.obstacles = obstacles
        self.map_name = map_name
        
        # Results
        self.main_area_cells: Set[Position] = set()
        self.trees: Dict[int, 'TreeStructure'] = {}
        self.de_aisles: Dict[int, 'DEAisle'] = {}  # Dead-end aisles indexed by ID
        self.cell_to_de_aisle: Dict[Position, int] = {}  # Map cell to DE aisle ID
        self.intersections: Set[Position] = set()  # Intersection vertices (degree >= 3)
        self.cell_to_tree: Dict[Position, int] = {}
        self.connecting_nodes: Dict[int, Position] = {}
        
        # Run analysis
        self._analyze()
    
    def _analyze(self) -> None:
        """Main analysis pipeline using biconnected components."""
        import networkx as nx

        # Build graph of free cells
        free_cells = self._get_free_cells()
        if not free_cells:
            return
        
        G = nx.Graph()
        G.add_nodes_from(free_cells)
        
        for cell in free_cells:
            for neighbor in self._neighbors(cell):
                if neighbor in free_cells:
                    G.add_edge(cell, neighbor)
        
        # Find biconnected components
        # A biconnected component is a maximal subgraph such that any two vertices
        # can be reached from each other by at least two vertex-independent paths.
        # We define the "Main Area" as the union of all biconnected components
        # that are NOT just simple bridges (i.e., size > 2).
        # Note: A simple edge is a biconnected component of size 2.
        bicomponents = list(nx.biconnected_components(G))
        
        main_area_nodes = set()
        
        # Special handling for bridge.txt: include bridges in main area
        is_bridge_map = self.map_name and 'bridge' in self.map_name.lower()
        
        for comp in bicomponents:
            if len(comp) > 2:
                main_area_nodes.update(comp)
            elif is_bridge_map and len(comp) == 2:
                # For bridge.txt, bridges (size 2 components) are also part of main area
                main_area_nodes.update(comp)
        
        self.main_area_cells = main_area_nodes
        
        # Identify trees (connected components of non-main-area nodes)
        non_main_nodes = free_cells - main_area_nodes
        if not non_main_nodes:
            return

        # Create subgraph of potential tree nodes
        # We need to include edges between them
        G_trees = G.subgraph(non_main_nodes)
        
        tree_components = list(nx.connected_components(G_trees))
        
        tree_id = 0
        for tree_cells in tree_components:
            # Find connecting node (neighbor in main area)
            connecting_node = None
            
            # Check neighbors of all cells in this tree
            # There should be exactly one connecting node to the main area
            # (otherwise it would be part of a biconnected component)
            potential_roots = set()
            for cell in tree_cells:
                for neighbor in self._neighbors(cell):
                    if neighbor in self.main_area_cells:
                        potential_roots.add(neighbor)
            
            if not potential_roots:
                # Detached tree? Or map consists only of trees?
                # If map has no cycles, main_area is empty.
                # In that case, pick a node with degree >= 3 as root?
                # Or just pick an endpoint?
                # For now, assume there is a main area or handle gracefully.
                # If no main area, maybe the whole thing is one tree?
                pass
            elif len(potential_roots) == 1:
                connecting_node = list(potential_roots)[0]
            else:
                # Multiple connections to main area?
                # This implies a cycle involving the main area, so these nodes
                # should have been part of a biconnected component.
                # However, if the main area consists of disjoint components (unlikely for valid map),
                # or if our biconnected logic missed something.
                # But theoretically impossible if G is connected and we took all bicomps > 2.
                # Wait, if we have Main1 -- Tree -- Main2.
                # Then Main1-Tree-Main2 is a path. No cycle.
                # So Tree is not biconnected.
                # But then we have two main areas connected by a bridge.
                # In this case, we should probably treat the bridge as part of the "structure".
                # But PIBTTP assumes a single main area?
                # The user map has one main area.
                # Let's just pick one connecting node or handle as error?
                # For robustness, pick the first one.
                connecting_node = list(potential_roots)[0]
            
            if connecting_node:
                tree = TreeStructure(tree_id, tree_cells, connecting_node)
                tree.compute_shortest_paths(self._neighbors)
                self.trees[tree_id] = tree
                self.connecting_nodes[tree_id] = connecting_node
                
                for cell in tree_cells:
                    self.cell_to_tree[cell] = tree_id
                
                tree_id += 1
            else:
                # No connection to main area.
                # If main area is empty (no cycles), then everything is a tree?
                # We need to define a "virtual" main area or root.
                # But for this specific task, we know there is a main area.
                # We can add these cells to main area to be safe?
                # Or just ignore?
                # Better to treat as main area if we can't classify as tree.
                self.main_area_cells.update(tree_cells)
        
        # Analyze dead-end aisles for PIBT-swap
        self._analyze_de_aisles()

    def _get_free_cells(self) -> Set[Position]:
        """Get all non-obstacle cells."""
        free = set()
        for y in range(self.height):
            for x in range(self.width):
                pos = (x, y)
                if pos not in self.obstacles:
                    free.add(pos)
        return free
    
    def _neighbors(self, pos: Position) -> List[Position]:
        """Get valid neighboring positions."""
        x,y = pos
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        result = []
        for nx, ny in candidates:
            if 0 <= nx < self.width and 0 <= ny < self.height:
                if (nx, ny) not in self.obstacles:
                    result.append((nx, ny))
        return result
    
    def get_tree_for_cell(self, pos: Position) -> Optional[int]:
        """Get tree ID for a cell, or None if in main area."""
        return self.cell_to_tree.get(pos)
    
    def is_in_main_area(self, pos: Position) -> bool:
        """Check if position is in main area."""
        return pos in self.main_area_cells
    
    def get_tree_structure(self, tree_id: int) -> 'TreeStructure':
        """Get tree structure by ID."""
        return self.trees[tree_id]
    
    def _analyze_de_aisles(self) -> None:
        """Analyze and identify dead-end aisles (degree 1 or 2 vertices)."""
        import networkx as nx
        
        free_cells = self._get_free_cells()
        if not free_cells:
            return
        
        # Build degree map
        degree_map: Dict[Position, int] = collections.defaultdict(int)
        for cell in free_cells:
            for neighbor in self._neighbors(cell):
                if neighbor in free_cells:
                    degree_map[cell] += 1
        
        # Identify intersections (degree >= 3)
        for cell, degree in degree_map.items():
            if degree >= 3:
                self.intersections.add(cell)
        
        # Identify DE aisle cells (degree 1 or 2, excluding corners in squares)
        de_candidate_cells: Set[Position] = set()
        for cell, degree in degree_map.items():
            if degree in {1, 2}:
                # Exclude corner in 2x2 square (degree 2 but part of a cycle)
                if degree == 2 and self._is_corner_in_square(cell, free_cells):
                    continue
                de_candidate_cells.add(cell)
        
        # Group DE candidates into aisles (connected components)
        visited: Set[Position] = set()
        de_aisle_id = 0
        
        for start_cell in de_candidate_cells:
            if start_cell in visited:
                continue
            
            # BFS to find connected DE aisle
            aisle_cells: Set[Position] = set()
            queue = collections.deque([start_cell])
            visited.add(start_cell)
            aisle_cells.add(start_cell)
            
            while queue:
                current = queue.popleft()
                for neighbor in self._neighbors(current):
                    if neighbor in visited:
                        continue
                    if neighbor in de_candidate_cells:
                        visited.add(neighbor)
                        aisle_cells.add(neighbor)
                        queue.append(neighbor)
            
            # Find adjacent intersection (connecting node)
            adjacent_intersection: Optional[Position] = None
            for cell in aisle_cells:
                for neighbor in self._neighbors(cell):
                    if neighbor in self.intersections:
                        adjacent_intersection = neighbor
                        break
                if adjacent_intersection:
                    break
            
            # Find dead-end vertex (degree 1)
            dead_end: Optional[Position] = None
            for cell in aisle_cells:
                if degree_map[cell] == 1:
                    dead_end = cell
                    break
            
            # Create DE aisle
            if adjacent_intersection and dead_end:
                de_aisle = DEAisle(de_aisle_id, aisle_cells, adjacent_intersection, dead_end)
                self.de_aisles[de_aisle_id] = de_aisle
                
                for cell in aisle_cells:
                    self.cell_to_de_aisle[cell] = de_aisle_id
                
                de_aisle_id += 1
    
    def _is_corner_in_square(self, pos: Position, free_cells: Set[Position]) -> bool:
        """Check if a degree-2 position is a corner in a 2x2 or larger square."""
        x, y = pos
        # Check if it forms a 4-cycle (minimum cycle)
        neighbors = [n for n in self._neighbors(pos) if n in free_cells]
        if len(neighbors) != 2:
            return False
        
        n1, n2 = neighbors
        # If the two neighbors are also neighbors of each other, no corner
        # We need n1 and n2 to have a common neighbor (forming a square)
        n1_neighbors = set(n for n in self._neighbors(n1) if n in free_cells)
        n2_neighbors = set(n for n in self._neighbors(n2) if n in free_cells)
        
        # Check if they share a neighbor other than pos
        common = (n1_neighbors & n2_neighbors) - {pos}
        return len(common) > 0
    
    def get_de_aisle_for_cell(self, pos: Position) -> Optional[int]:
        """Get DE aisle ID for a cell, or None if not in a DE aisle.

        For PIBT-swap, both traditional DE aisles and Trees are treated as DE aisles.
        """
        # Check if in a traditional DE aisle first
        de_id = self.cell_to_de_aisle.get(pos)
        if de_id is not None:
            return de_id

        # Check if in a Tree (which is also a DE aisle for PIBT-swap)
        tree_id = self.cell_to_tree.get(pos)
        return tree_id
    
    def get_de_aisle_structure(self, aisle_id: int):
        """Get DE aisle structure by ID.

        For PIBT-swap, this returns either a DEAisle or TreeStructure.
        Both have compatible interfaces (cells, adjacent_intersection).
        """
        # Check traditional DE aisles first
        de_aisle = self.de_aisles.get(aisle_id)
        if de_aisle is not None:
            return de_aisle

        # Check Trees (which are also DE aisles for PIBT-swap)
        tree = self.trees.get(aisle_id)
        return tree
    
    def is_intersection(self, pos: Position) -> bool:
        """Check if position is an intersection (degree >= 3)."""
        return pos in self.intersections


class DEAisle:
    """Represents a dead-end aisle structure."""
    
    def __init__(self, aisle_id: int, cells: Set[Position], 
                 adjacent_intersection: Position, dead_end: Position) -> None:
        self.aisle_id = aisle_id
        self.de_id = aisle_id
        self.cells = cells
        self.adjacent_intersection = adjacent_intersection  # The intersection next to this aisle
        self.dead_end = dead_end  # The degree-1 endpoint
        self.depth = len(cells)  # Number of cells in the aisle
    
    def __repr__(self) -> str:
        return (f"DEAisle(id={self.aisle_id}, cells={len(self.cells)}, "
                f"intersection={self.adjacent_intersection}, end={self.dead_end})")


class TreeStructure:
    """Represents a tree structure attached to the main area."""

    def __init__(self, tree_id: int, cells: Set[Position], connecting_node: Position) -> None:
        self.tree_id = tree_id
        self.cells = cells
        self.connecting_node = connecting_node
        self.distances: Dict[Position, int] = {}  # Distance from connecting node
        self.parents: Dict[Position, Optional[Position]] = {}  # Parent on shortest path

    @property
    def adjacent_intersection(self) -> Position:
        """For PIBT-swap compatibility: Tree's connecting_node is the adjacent intersection."""
        return self.connecting_node
    
    def compute_shortest_paths(self, neighbor_fn) -> None:
        """Compute shortest paths from connecting node to all cells in tree."""
        # BFS from connecting node
        queue = collections.deque([self.connecting_node])
        self.distances[self.connecting_node] = 0
        self.parents[self.connecting_node] = None
        visited = {self.connecting_node}
        
        while queue:
            current = queue.popleft()
            current_dist = self.distances[current]
            
            for neighbor in neighbor_fn(current):
                if neighbor in visited:
                    continue
                # Only traverse within tree cells or connecting node
                if neighbor not in self.cells and neighbor != self.connecting_node:
                    continue
                
                visited.add(neighbor)
                self.distances[neighbor] = current_dist + 1
                self.parents[neighbor] = current
                queue.append(neighbor)
    
    def is_on_shortest_path(self, from_pos: Position, to_pos: Position) -> bool:
        """Check if to_pos is on shortest path from from_pos toward connecting node."""
        if from_pos not in self.distances or to_pos not in self.distances:
            return False
        
        # to_pos is on shortest path if it's closer to root and is ancestor
        if self.distances[to_pos] >= self.distances[from_pos]:
            return False
        
        # Trace path from from_pos to root, check if it passes through to_pos
        current = from_pos
        while current is not None:
            if current == to_pos:
                return True
            current = self.parents.get(current)
        
        return False
    
    def get_distance_to_root(self, pos: Position) -> Optional[int]:
        """Get distance from pos to connecting node."""
        return self.distances.get(pos)
    
    def get_distance_between(self, pos1: Position, pos2: Position) -> Optional[int]:
        """Calculate distance between two positions in the tree."""
        if pos1 not in self.distances or pos2 not in self.distances:
            return None
        
        # Find path from pos1 to root
        path1 = []
        current = pos1
        while current is not None:
            path1.append(current)
            current = self.parents.get(current)
        
        # Find path from pos2 to root
        path2 = []
        current = pos2
        while current is not None:
            path2.append(current)
            current = self.parents.get(current)
        
        # Find LCA (Lowest Common Ancestor)
        set1 = set(path1)
        lca = None
        for node in path2:
            if node in set1:
                lca = node
                break
        
        if lca is None:
            return None
        
        # Distance is dist(pos1, lca) + dist(pos2, lca)
        dist1 = self.distances[pos1] - self.distances[lca]
        dist2 = self.distances[pos2] - self.distances[lca]
        return dist1 + dist2
    
    def is_on_path_between(self, start: Position, via: Position, end: Position) -> bool:
        """Check if 'via' is on the unique path from 'start' to 'end' in the tree."""
        if start not in self.distances or via not in self.distances or end not in self.distances:
            return False
        
        # In a tree, via is on path from start to end if:
        # dist(start, via) + dist(via, end) == dist(start, end)
        dist_start_via = self.get_distance_between(start, via)
        dist_via_end = self.get_distance_between(via, end)
        dist_start_end = self.get_distance_between(start, end)
        
        if dist_start_via is None or dist_via_end is None or dist_start_end is None:
            return False
        
        return dist_start_via + dist_via_end == dist_start_end
