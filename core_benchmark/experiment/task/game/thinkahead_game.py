import networkx as nx
from typing import Any, Dict, List, Optional
from ..thinkahead_maps.map import Map
from abc import ABC

class ThinkAheadGame(ABC):
    def __init__(self, map: Map):
        self.map: Map = map

    
class PlayThinkAhead(ThinkAheadGame):

    def __init__(self, map: Map):
        super().__init__(map) 
        self._graph: nx.Graph = map.to_nx()

        self.path: List[int] = [self.map.start_node]
        self.whole_path: List[int] = []

        self.actions_history: List[Dict[str, Any]] = []

    @property
    def current_node(self) -> Optional[int]:
        return self.path[-1]

    def visit_node(self, node_id: int) -> str:

        current = self.current_node 

        if not self._graph.has_edge(current, node_id):
            response = "Edge to node does not exist"
        elif node_id in self.path:
            response = "Node already visited"
        else:
            self.path.append(node_id)
            response = f"Moved to node {node_id}"

        self.actions_history.append({
            "action": "visit",
            "args": {"node_id": node_id},
            "response": response
        })

        return response

    # def backtrack_to_node(self, node_id: int) -> str:

    #     if node_id not in self.path:
    #         response = "Node has not been visited before. Cannot backtracking."
    #     elif node_id == self.current_node:
    #          response = f"Already at node {node_id}. No backtrack needed."
    #     else:
    #         target_index = self.path.index(node_id)
    #         self.path = self.path[:target_index + 1]
    #         response = f"Backtracked to node {node_id}"

    #     self.actions_history.append({
    #         "action": "backtrack",
    #         "args": {"node_id": node_id},
    #         "response": response
    #     })

    #     return response
    
    def reset_to_start(self) -> str:

        self.whole_path.append(self.path.copy())
        self.path = [self.map.start_node]
        response = f"Agent reset to start node {self.map.start_node}."

        self.actions_history.append({
            "action": "reset",
            "args": {"node_id": self.map.start_node},
            "response": response
        })

        return response

    def get_path(self) -> List[int]:
        return self.whole_path.copy()

    def get_actions_history(self) -> List[Dict[str, Any]]:
        return self.actions_history.copy()
    
    def is_optimal_path(self, path: List[int]) -> bool:

        path_rewards = [node for node in path if node in self.map.reward_node_ids]
        if set(path_rewards) != set(self.map.reward_node_ids):
            return False

        _, error = self.analyze_path_error(path)
        return error.get("type") == "no_error"
 