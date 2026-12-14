import networkx as nx
import matplotlib.pyplot as plt
import os
from typing import List, Optional

from experiment.experiment_configs import GraphNaming

from .map import Map
from ..task import Task

def plot_map(map_obj: Map, solution_path: Optional[List[int]] = None, output_filename: str = "outputs/maps/graph_plot.png"):
    G = map_obj.to_nx()
    positions = {node_id: (G.nodes[node_id]['position'].x, G.nodes[node_id]['position'].y) for node_id in G.nodes()}

    node_colors = []
    for node_id in G.nodes():
        if node_id == map_obj.start_node:
            node_colors.append("green")
        elif G.nodes[node_id].get('reward', False):
            node_colors.append("orange")
        else:
            node_colors.append("lightblue")

    edge_colors = ["gray"] * len(G.edges())
    edge_widths = [1.0] * len(G.edges())
    if solution_path and len(solution_path) > 1:
        path_edges = list(zip(solution_path[:-1], solution_path[1:]))
        edge_list = list(G.edges())
        for i, edge in enumerate(edge_list):
            if edge in path_edges or (edge[1], edge[0]) in path_edges:
                edge_colors[i] = "red"
                edge_widths[i] = 2.5

    fig_width = max(10, map_obj.size.x + 2)
    fig_height = max(10, map_obj.size.y + 2)
    plt.figure(figsize=(fig_width, fig_height))

    nx.draw(
        G, pos=positions, with_labels=True, node_size=700, node_color=node_colors,
        font_weight="bold", edge_color=edge_colors, width=edge_widths, font_size=10
    )

    plt.savefig(output_filename, format="png", dpi=300, bbox_inches='tight')
    plt.close() 


if __name__ == "__main__":

    with open("experiment/task/thinkahead_maps/maps_main_exp.txt", "r") as f:
        trialIDs = f.read().split()

    for trialID in trialIDs:
        task = Task(trialID,
                    graph_naming=GraphNaming.RANDOM_NAMING)
        plot_map(task.map, output_filename=f"experiment/task/thinkahead_maps/map_plots/random_naming/{trialID}.png")