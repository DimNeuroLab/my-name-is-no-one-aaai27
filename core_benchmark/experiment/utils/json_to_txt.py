import os
from typing import Any, Dict, List

def json_to_txt(data: Dict[str, Any]) -> str:
    start_node = data.get("start")
    nodes_data = data.get("nodes", [])
    edges_data = data.get("links", [])

    node_ids: List[Any] = sorted([node.get("ID") for node in nodes_data])
    reward_node_ids: List[Any] = sorted([node.get("ID") for node in nodes_data if node.get("reward") == 1])
    edge_pairs: List[tuple[Any, Any]] = [(edge.get("SOURCE"), edge.get("TARGET")) for edge in edges_data]

    output_lines = []

    output_lines.append("# All available node IDs in the graph")
    output_lines.append(f"Nodes: {', '.join(map(str, node_ids))}")
    output_lines.append("")

    output_lines.append("# The node where the path must begin")
    output_lines.append(f"Start Node: {start_node}")
    output_lines.append("")

    output_lines.append("# Nodes that must be visited")
    output_lines.append("Reward Nodes:")
    for reward_id in reward_node_ids:
        output_lines.append(f"reward: {reward_id}")
    output_lines.append("")

    output_lines.append("# Allowed connections between nodes")
    output_lines.append("Connections:")
    connection_lines = []
    for u, v in edge_pairs:
        connection_lines.append(f"connected: {u} {v}")
        connection_lines.append(f"connected: {v} {u}")

    output_lines.extend(connection_lines)

    return "\n".join(output_lines)