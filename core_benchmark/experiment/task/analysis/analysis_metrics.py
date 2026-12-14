from __future__ import annotations
from dataclasses import dataclass, asdict, field
from enum import Enum
from typing import Optional, Dict, Any, List

class ErrorType(str, Enum):
    INVALID_CONNECTION = "invalid_connection"
    NON_EXISTENT_NODE = "non_existent_node"
    NODE_REVISITED = "node_revisited"
    STARTED_FROM_WRONG_NODE = "started_from_wrong_node"
    NO_ERROR = "no_error"

@dataclass(slots=True, frozen=True)
class Error:
    err_type: ErrorType
    origin: Optional[int] = None
    target: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.err_type.value,
            "origin_node_value": self.origin,
            "attempted_target_node_value": self.target,
        }


class GameOutcome(str, Enum):
    SUCCESS = "success"
    ERROR = "error"
    MISTAKE_ERROR = "mistake-error"
    MISTAKE_DEADEND_ERROR = "mistake-deadend-error"


@dataclass(slots=True)
class PathAnalysisMetrics:
    depth_id: int = None
    grid_size: str = None
    total_rewards_on_map_count: int = 0
    all_reward_nodes_on_map: List[int] = field(default_factory=list)

    original_path: List[int] = field(default_factory=list)
    original_path_length: int = 0
    error_details: Optional[Error] = None

    valid_path_segment: List[int] = field(default_factory=list)
    valid_path_length: int = 0
    path_until_mistake: List[int] = field(default_factory=list)
    path_until_mistake_length: int = 0

    rewards_nodes_in_valid_segment: List[int] = field(default_factory=list)
    percentage_total_rewards_collected_in_valid_segment: float = 0.0
    task_completed_successfully: bool = False

    available_moves_from_end_of_valid_segment: List[int] = field(default_factory=list)
    
    label: GameOutcome = None
    
    available_moves_valid_path: Optional[List[int]] = None
    neighbors_valid_path: Optional[List[int]] = None
    
    solving_path: Optional[List[int]] = None # optimal path to solve the task from mistake point
    solving_path_length: Optional[int] = None

    max_reward_after_mistake: int = None
    path_max_rewards_and_length_after_mistake: List[int] = None
    mistake_was_greedy_choice: List[int] = None

    mistake_was_next_number: bool = None
    mistake_was_next_node_in_graph_description: bool = None
    mistake_was_first_node_in_neighbors: bool = None

    def to_dict(self) -> dict:
        return asdict(self)


class Metrics(str, Enum):
    depth_id = 'depth_id'
    grid_size = 'grid_size'
    total_rewards_on_map_count = 'total_rewards_on_map_count'
    all_reward_nodes_on_map = 'all_reward_nodes_on_map'
    original_path = 'original_path'
    original_path_length = 'original_path_length'
    error_details = 'error_details'
    valid_path_segment = 'valid_path_segment'
    valid_path_length = 'valid_path_length'
    path_until_mistake = 'path_until_mistake'
    rewards_nodes_in_valid_segment = 'rewards_nodes_in_valid_segment'
    percentage_total_rewards_collected_in_valid_segment = 'percentage_total_rewards_collected_in_valid_segment'
    task_completed_successfully = 'task_completed_successfully'
    available_moves_from_end_of_valid_segment = 'available_moves_from_end_of_valid_segment'
    label = 'label'
    available_moves_valid_path = 'available_moves_valid_path'
    neighbors_valid_path = 'neighbors_valid_path'
    solving_path = 'solving_path'
    solving_path_length = 'solving_path_length'
    max_reward_after_mistake = 'max_reward_after_mistake'
    path_max_rewards_and_length_after_mistake = 'path_max_rewards_and_length_after_mistake'
    mistake_was_greedy_choice = 'mistake_was_greedy_choice'
    mistake_was_next_node_in_graph_description = "mistake_was_next_node_in_graph_description"
    mistake_was_first_node_in_neighbors = "mistake_was_first_node_in_neighbors"

