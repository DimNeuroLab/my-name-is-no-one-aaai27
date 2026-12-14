import yaml
import json
import os
from typing import Any, Dict, List, Optional

from experiment.task.thinkahead_maps.map import Map
from experiment.task.analysis.analyzer import Analyzer
from experiment.experiment_configs import PROJECT_ROOT, TaskDescriptionID, GraphDescriptionOrder, GraphNaming
from experiment.task.graph_description import GraphDescriber


class Task:
    def __init__(self, trialID: str, 
                 task_desc_id: TaskDescriptionID = TaskDescriptionID.ZERO,
                 graph_naming: GraphNaming = GraphNaming.RANDOM_NAMING,
                 graph_description_order: GraphDescriptionOrder = GraphDescriptionOrder.SORTED_NODES_SORTED_EDGES,
                 task_desc_path: str = "experiment/task/task_descriptions.yaml"):
    
        self.trialID = trialID
        self.task_desc_id = task_desc_id
        self.graph_naming = graph_naming
        self.graph_description_order = graph_description_order

        self.input_map_dir = os.path.join(
            PROJECT_ROOT,
            "experiment",
            "task",
            "thinkahead_maps",
            "exp_maps",
            str(self.graph_naming))
  
        self.map_path = os.path.join(self.input_map_dir, f"{trialID}.json")
        self.task_desc_path = task_desc_path
        self.adjacency_list: Dict[int, List[int]] = None

        self._map: Optional[Map] = None
        self._analyzer: Optional[Analyzer] = None
        self._task_description: Optional[str] = None
        self._graph_description: Optional[str] = None

    @property
    def map(self) -> Map:
        if self._map is None:
            with open(self.map_path, "r", encoding="utf-8") as f:
                raw_map_data = json.load(f)
            self._map = Map.from_json(raw_map_data)
        return self._map

    @property
    def analyzer(self) -> Analyzer:
        if self._analyzer is None:
            _ = self.graph_description # initialize adjancy list
            self._analyzer = Analyzer(self.map, self.adjacency_list)
        return self._analyzer

    @property
    def task_description(self) -> str:
        if self._task_description is None:
            with open(self.task_desc_path, "r", encoding="utf-8") as f:
                data: Dict[str, Any] = yaml.safe_load(f)
            self._task_description = data.get(str(self.task_desc_id.value), "")
        return self._task_description

    @property
    def graph_description(self) -> str:
        if self._graph_description is None:
            describer = GraphDescriber(map = self.map,
                                       order=self.graph_description_order,
                                       naming = self.graph_naming,
                                       task_desc_id_value=int(self.task_desc_id.value))
            text, adjacency_list = describer.make_graph_description()
            self.adjacency_list = adjacency_list
            self._graph_description = text

        return self._graph_description
