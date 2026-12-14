from typing import Dict, List, Optional, Tuple
import networkx as nx
from ..thinkahead_maps.map import Map
from collections import deque
from .analysis_metrics import Error, ErrorType, GameOutcome, PathAnalysisMetrics
from itertools import pairwise 

class Analyzer():

    def __init__(self, map: Map, adjacency_list: Dict[int, List[int]] = None):
        self.map: Map = map
        self._graph: nx.Graph = map.to_nx()
        self.adjacency_list = adjacency_list
    

    def analyze_path_for_error(self, path: List[int]) -> Tuple[List[int], Optional[Error]]:

        if not path:
            raise ValueError("Path cannot be empty.")
        if not all(isinstance(n, int) for n in path):
            raise ValueError("Path must be a list of integers.")

        current_valid_path: List[int] = []

        # --- Check the first node ---
        start_node = path[0]
        if self.map.start_node != start_node:
            return [], Error(ErrorType.STARTED_FROM_WRONG_NODE, origin=start_node)

        current_valid_path.append(start_node)

        # --- Iterate over node pairs ---
        for prev_node, node in pairwise(path):
            # Next node must exist
            if not self._graph.has_node(node):
                return current_valid_path, Error(ErrorType.NON_EXISTENT_NODE, origin=prev_node, target=node)

            # Edge must exist
            if not self._graph.has_edge(prev_node, node):
                return current_valid_path, Error(ErrorType.INVALID_CONNECTION, origin=prev_node, target=node)

            # No revisits in the current attempt
            if node in current_valid_path:
                return current_valid_path, Error(ErrorType.NODE_REVISITED, origin=prev_node, target=node)

            current_valid_path.append(node)

        # --- Entire path is valid ---
        return current_valid_path, Error(ErrorType.NO_ERROR)

        
    def empty_path_analysis_metrics(self) -> PathAnalysisMetrics:
        """Creates a new PathAnalysisMetrics instance with default values."""
        return PathAnalysisMetrics(
            depth_id=self.map.depth_id,
            grid_size=str(self.map.size),
            total_rewards_on_map_count=len(self.map.reward_node_ids),
            all_reward_nodes_on_map=list(self.map.reward_node_ids),
        )

    def analyze_path(self, path_to_analyze: List[int], simple: bool = False) -> PathAnalysisMetrics:
        """Analyzes a path and returns a fully populated PathAnalysisMetrics object."""

        metrics = self.empty_path_analysis_metrics()

        # 1) Input capture
        metrics.original_path = list(path_to_analyze)
        metrics.original_path_length = len(path_to_analyze)

        # 2) Structural validity
        current_valid_path, error_details = self.analyze_path_for_error(path_to_analyze)
        metrics.error_details = error_details.to_dict()

        # Early exit for critical error
        if error_details.err_type == ErrorType.STARTED_FROM_WRONG_NODE:
            return metrics

        # 3) Valid segment basics
        metrics.valid_path_segment = current_valid_path
        metrics.valid_path_length = len(current_valid_path)

        # 4) Rewards and success
        reward_nodes_set = set(self.map.reward_node_ids)
        metrics.rewards_nodes_in_valid_segment = self._rewards_in_path(current_valid_path, reward_nodes_set)
        metrics.percentage_total_rewards_collected_in_valid_segment = self._safe_percentage(
            len(metrics.rewards_nodes_in_valid_segment), metrics.total_rewards_on_map_count
        )
        metrics.task_completed_successfully = reward_nodes_set.issubset(set(current_valid_path))

        # 5) Local topology (end-of-path and per-position)
        metrics.available_moves_from_end_of_valid_segment = self._available_moves(current_valid_path)
        moves_map, neighbors_map = self._path_neighbors_and_moves(current_valid_path)
        metrics.available_moves_valid_path = moves_map
        metrics.neighbors_valid_path = neighbors_map


        # If already successful, assign label and finish
        if metrics.task_completed_successfully:
            metrics.label = GameOutcome.SUCCESS
            return metrics

        # 6) Mistake point and shortest solving path from there
        path_until_mistake, solving_path = self.find_last_solvable_point(current_valid_path)
        metrics.path_until_mistake = path_until_mistake
        metrics.path_until_mistake_length = len(path_until_mistake)

        if len(path_until_mistake) == len(current_valid_path):
            metrics.label = GameOutcome.ERROR
            return metrics

        if not simple:
            metrics.solving_path = solving_path
            metrics.solving_path_length = len(solving_path)

            path_including_mistake = current_valid_path[:len(path_until_mistake)+1]
            metrics.max_reward_after_mistake, metrics.path_max_rewards_and_length_after_mistake = self.mistake_metrics(path_including_mistake)
            metrics.mistake_was_greedy_choice = self.greedy_choice(path_including_mistake)

            # 7) follows presentation of graph
            mistake_node = path_including_mistake[-1]
            
            before_mistake_node = path_including_mistake[-2]

            metrics.mistake_was_next_number = mistake_node == before_mistake_node+1
            metrics.mistake_was_first_node_in_neighbors = self.adjacency_list[before_mistake_node][0] == mistake_node

        # 8) Outcome label
        metrics.label = self._derive_label(
            metrics.task_completed_successfully,
            metrics.path_until_mistake,
            metrics.valid_path_segment,
            metrics.available_moves_from_end_of_valid_segment,
        )

        return metrics

    # ------------------------ internal helpers ------------------------ #
    def _safe_percentage(self, numer: int, denom: int) -> float:
        return (numer / denom) * 100 if denom else 0.0

    def _rewards_in_path(self, path: List[int], reward_nodes_set: set[int]) -> List[int]:
        return [node for node in path if node in reward_nodes_set]

    def _available_moves(self, path: List[int]) -> List[int]:
        if not path:
            return []
        last = path[-1]
        visited = set(path)
        return [n for n in self._graph.neighbors(last) if n not in visited]

    def _derive_label(
        self,
        success: bool,
        path_until_mistake: List[int],
        valid_path_segment: List[int],
        available_moves_from_end: List[int],
    ) -> GameOutcome:
        if success:
            return GameOutcome.SUCCESS
        if len(path_until_mistake) == len(valid_path_segment):
            return GameOutcome.ERROR
        if len(path_until_mistake) < len(valid_path_segment) and available_moves_from_end:
            return GameOutcome.MISTAKE_ERROR
        return GameOutcome.MISTAKE_DEADEND_ERROR




    def available_moves_all_path_positions(self, path_to_check: list[int]) -> Dict[int, list[int]]:
        moves, _ = self._path_neighbors_and_moves(path_to_check)
        return moves

    def neighbors_all_path_positions(self, path_to_check: list[int]) -> Dict[int, list[int]]:
        _, neighbors = self._path_neighbors_and_moves(path_to_check)
        return neighbors

    def _path_neighbors_and_moves(self, path: List[int]) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
        moves: Dict[int, List[int]] = {}
        neighbors: Dict[int, List[int]] = {}
        for i, node in enumerate(path):
            prefix = set(path[:i])
            nbrs = list(self._graph.neighbors(node))
            neighbors[node] = nbrs
            moves[node] = [n for n in nbrs if n not in prefix]
        return moves, neighbors
    

    def find_shortest_path_collecting_rewards_bfs(self, path: List[int]) -> Optional[List[int]]:
        """
        BFS-based function to find the shortest path to collect all remaining rewards
        without revisiting any node. Returns None if impossible.
        """
        current_pos = path[-1]
        idx_solving_part = len(path)

        visited_nodes = set(path)
        
        unvisited_rewards = set(self.map.reward_node_ids) - visited_nodes
        if not unvisited_rewards:
            return path

        # BFS queue: (current_node, rewards_collected_set, visited_nodes_set, path_so_far)
        queue = deque()
        queue.append((current_pos, frozenset(), visited_nodes.copy(), list(path)))

        while queue:
            node, rewards_collected, visited, path_so_far = queue.popleft()

            # Collect reward if on an unvisited reward node
            if node in unvisited_rewards:
                rewards_collected = rewards_collected | {node}
                if rewards_collected == unvisited_rewards:
                    return path_so_far[idx_solving_part:]  # shortest path found

            # Expand neighbors without revisiting nodes
            for neighbor in self._graph.neighbors(node):
                if neighbor not in visited:
                    queue.append((
                        neighbor,
                        rewards_collected,
                        visited | {neighbor},
                        path_so_far + [neighbor]
                    ))

        # No path exists
        return None

    
    def find_last_solvable_point(self, path: List[int]) -> Tuple[List[int], List[int]]:
        """
        Find the last point in the path where the problem is still solvable (all remaining rewards
        can be collected without revisiting nodes). Returns:
            path_until_mistake: the portion of path that is still solvable
            solving_path: shortest path from last solvable point to collect remaining rewards, or []
        """
        assert path is not None and len(path) > 0, "Path must be a non-empty list."
        assert self.map.start_node == path[0], f"Path must start from the map's start node: {self.map.start_node} != {path[0]}"

        #check if path still solvable from end
        solving_path = self.find_shortest_path_collecting_rewards_bfs(path)
        if solving_path is not None:
            return path, solving_path

        left, right = 1, len(path)
        last_solvable_len = 1  # Minimum: empty path is always solvable

        # Binary search to find the last solvable index
        while left <= right:
            mid = (left + right) // 2
            subpath = path[:mid]

            # Use BFS-based shortest path to check solvability
            solving_path = self.find_shortest_path_collecting_rewards_bfs(subpath)
            if solving_path is not None:
                last_solvable_len = mid
                left = mid + 1  # try a later point
            else:
                right = mid - 1  # try an earlier point

        # Compute results
        path_until_mistake = path[:last_solvable_len]
        solving_path = self.find_shortest_path_collecting_rewards_bfs(path_until_mistake)

        return path_until_mistake, solving_path
    

    def mistake_metrics(self, path_including_mistake):
        """
        Compute max_number_of_rewards_from_mistake and max_path_length_from_mistake_including_max_rewards.
        """

        start = path_including_mistake[-1] # this is the mistake node...

        # Build the subgraph of unvisited nodes
        remaining_nodes = set(self._graph.nodes()) - set(path_including_mistake[:-1])
        unvisited_rewards = set(self.map.reward_node_ids) - set(path_including_mistake)

        G_sub = self._graph.subgraph(remaining_nodes).copy()

        # If the start node is not in the subgraph, return zeros
        if start not in G_sub:
            raise ValueError("Invalid path given or wrong map loaded...")

        # -----------------------------
        # 1. Enumerate all simple paths from the mistake node
        # -----------------------------
        all_paths = []

        def dfs(node, visited, path):
            all_paths.append(list(path))
            for nbr in G_sub.neighbors(node):
                if nbr not in visited:
                    visited.add(nbr)
                    path.append(nbr)
                    dfs(nbr, visited, path)
                    path.pop()
                    visited.remove(nbr)

        dfs(start, {start}, [start])

        # -----------------------------
        # 2. Compute L_max and R_max
        # -----------------------------
        max_path = []
        max_path_len = 0
        max_reward = 0
        for p in all_paths:
            reward_count = sum(1 for n in p if n in unvisited_rewards)
            if reward_count > max_reward or (reward_count == max_reward and len(p) > max_path_len):
                max_path = p
                max_path_len = len(p)
                max_reward = reward_count

        return max_reward, max_path
    

    def greedy_choice(self, path_including_mistake):

        mistake_node = path_including_mistake[-1]
        #decision_node = path_including_mistake[-2]
        available_moves = self._available_moves(path_including_mistake[:-1])
        unvisited_rewards = set(self.map.reward_node_ids) - set(path_including_mistake[:-1])

        remaining_nodes = set(self._graph.nodes()) - set(path_including_mistake[:-1])
        G_sub = self._graph.subgraph(remaining_nodes).copy()

        # Compute distance from each neighbor to closest reward
        UNREACHABLE = 10**9

        min_distance = UNREACHABLE
        best_nodes = set()

        for nbr in available_moves:
            try:
                dist_to_nearest = min(
                    nx.shortest_path_length(G_sub, nbr, r) for r in unvisited_rewards
                )
            except nx.NetworkXNoPath:
                dist_to_nearest = UNREACHABLE

            if dist_to_nearest < min_distance:
                min_distance = dist_to_nearest
                best_nodes = {nbr}
            elif dist_to_nearest == min_distance and dist_to_nearest < UNREACHABLE:
                best_nodes.add(nbr)

        greedy = mistake_node in best_nodes
        return greedy