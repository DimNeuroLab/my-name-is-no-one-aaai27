from typing import Dict, List, Tuple

from experiment.task.thinkahead_maps.map import Map
from experiment.experiment_configs import GraphDescriptionOrder, GraphNaming


class GraphDescriber:
    def __init__(self, 
                 map: Map, 
                 order: GraphDescriptionOrder,
                 naming: GraphNaming,
                 task_desc_id_value: int,):

        self.map = map
        self.order = order
        self.naming = naming
        self.task_desc_id_value = task_desc_id_value

    def make_graph_description(self) -> Tuple[str, Dict[int, List[int]]]:
        node_ids = [node.id for node in self.map.nodes]
        reward_node_ids = self.map.reward_node_ids
        start_node_id = self.map.start_node
        adjacency_list = self._build_adjacency_list(node_ids)
        optimal_path = self.map.optimal_path
        optimal_node_mapping = self.map.optimal_node_mapping

        if self.order == GraphDescriptionOrder.SORTED_NODES_SORTED_EDGES:
            node_ids = self._sorted_nodes(node_ids)
            reward_node_ids = self._sorted_rewards(reward_node_ids)
            adjacency_list = self._sorted_edges(adjacency_list, node_ids)
        elif self.order == GraphDescriptionOrder.SORTED_NODES_OPTIMAL_ORDERED_EDGES:
            node_ids = self._sorted_nodes(node_ids)
            reward_node_ids = self._sorted_rewards(reward_node_ids)
            adjacency_list = self._optimal_edges(adjacency_list, optimal_node_mapping, optimal_path)
        elif self.order == GraphDescriptionOrder.OPTIMAL_ORDERED_NODES_SORTED_EDGES:
            node_ids = self._optimal_nodes(node_ids, optimal_node_mapping)
            reward_node_ids = self._optimal_rewards(reward_node_ids, optimal_node_mapping)
            adjacency_list = self._sorted_edges(adjacency_list, node_ids)
        elif self.order == GraphDescriptionOrder.OPTIMAL_ORDERED_NODES_OPTIMAL_ORDERED_EDGES:
            node_ids = self._optimal_nodes(node_ids, optimal_node_mapping)
            reward_node_ids = self._optimal_rewards(reward_node_ids, optimal_node_mapping)
            adjacency_list = self._optimal_edges(adjacency_list, optimal_node_mapping, optimal_path)
        else:
            raise ValueError(f"Unknown GraphDescriptionOrder: {self.order}")

        if self.task_desc_id_value % 2 == 0:
            text = self._format_as_adjacency(node_ids, start_node_id, reward_node_ids, adjacency_list)
        else:
            text = self._format_as_incident(node_ids, start_node_id, reward_node_ids, adjacency_list)

        return text, adjacency_list

    def _build_adjacency_list(self, node_ids: List[int]) -> Dict[int, List[int]]:
        adjacency_list: Dict[int, List[int]] = {nid: [] for nid in node_ids}
        for edge in self.map.edges:
            adjacency_list[edge.source].append(edge.target)
            adjacency_list[edge.target].append(edge.source)
        return adjacency_list

    def _sorted_nodes(self, node_ids: List[int]) -> List[int]:
        # For optimal naming, shuffle deterministically with a constant seed
        if self.naming == GraphNaming.OPTIMAL_NAMING:
            import random
            rng = random.Random(42)
            shuffled = list(node_ids)
            rng.shuffle(shuffled)
            return shuffled
        # For other naming, just sort ascending
        return sorted(node_ids)

    def _sorted_rewards(self, reward_node_ids: List[int]) -> List[int]:
        return sorted(reward_node_ids)

    def _sorted_edges(self, adjacency_list: Dict[int, List[int]], node_order: List[int]) -> Dict[int, List[int]]:
        for node in node_order:
            adjacency_list[node] = sorted(adjacency_list[node])
        return adjacency_list

    def _optimal_nodes(self, node_ids: List[int], mapping: Dict[int, int]) -> List[int]:
        return sorted(node_ids, key=lambda node: mapping.get(str(node)))

    def _optimal_edges(self, adjacency_list: Dict[int, List[int]], mapping: Dict[int, int], optimal_path: List[int] | None) -> Dict[int, List[int]]:
        # Reorder neighbors: path successor first, then by mapping
        optimal_adjacency_list = {n: [] for n in adjacency_list.keys()}

        # Validate optimal_path edges exist when optimal_path is provided
        if optimal_path:
            edges = self.map.edges
            for src, tgt in zip(optimal_path[:-1], optimal_path[1:]):
                exists = any(
                    (edge.source == src and edge.target == tgt) or
                    (edge.source == tgt and edge.target == src)
                    for edge in edges
                )
                if not exists:
                    raise ValueError(f"Link {src} -> {tgt} does not exist in the original links.")

        # Helper to get the successor on the optimal path for a node
        successor_for: Dict[int, int] = {}
        if optimal_path:
            for i in range(len(optimal_path) - 1):
                successor_for[optimal_path[i]] = optimal_path[i + 1]

        # Build reordered adjacency per node
        for node, neighbors in adjacency_list.items():
            # Determine path successor if applicable and present in neighbors
            first_neighbor: List[int] = []
            succ = successor_for.get(node)
            if succ is not None and succ in neighbors:
                first_neighbor = [succ]

            # Remaining neighbors excluding the chosen successor
            remaining = [n for n in neighbors if n != succ]
            remaining_sorted = sorted(remaining, key=lambda nid: mapping.get(str(nid)))

            optimal_adjacency_list[node] = first_neighbor + remaining_sorted

        return optimal_adjacency_list

    def _optimal_rewards(self, reward_node_ids: List[int], mapping: Dict[int, int]) -> List[int]:
        return sorted(reward_node_ids, key=lambda rid: mapping.get(str(rid)))

    def _format_as_adjacency(self, node_ids: List[int], start_node_id: int,
                             reward_node_ids: List[int], adjacency_list: Dict[int, List[int]]) -> str:
        all_nodes_str = ", ".join(map(str, node_ids))
        lines: List[str] = [
            f"G describes a graph among nodes {all_nodes_str}.",
            "",
            f"Start Node: {start_node_id}",
            f"Reward Nodes: {', '.join(map(str, reward_node_ids))}",
            "",
            "The edges in G are:"
        ]
        for nid in node_ids:
            neighbors = adjacency_list[nid]
            neighbors_str = ", ".join(map(str, neighbors))
            lines.append(f"{nid}: [{neighbors_str}]")
        return "\n".join(lines)

    def _format_as_incident(self, node_ids: List[int], start_node_id: int,
                            reward_node_ids: List[int], adjacency_list: Dict[int, List[int]]) -> str:
        all_nodes_str = ", ".join(map(str, node_ids))
        lines: List[str] = [
            f"G describes a graph among nodes {all_nodes_str}.",
            "",
            f"Start Node: {start_node_id}",
            f"Reward Nodes: {', '.join(map(str, reward_node_ids))}",
            "",
            "In this graph:"
        ]
        for nid in node_ids:
            neighbors = adjacency_list[nid]
            neighbors_str = ", ".join(map(str, neighbors))
            connection_noun = "node" if len(neighbors) == 1 else "nodes"
            lines.append(f"Node {nid} is connected to {connection_noun} {neighbors_str}.")
        return "\n".join(lines)

