import networkx as nx
import functools
from dataclasses import dataclass
from typing import Any, Dict, List

@dataclass
class XY:
  x: int
  y: int

  def __str__(self):
    return f"X{self.x}Y{self.y}"

@dataclass
class Node:
  reward: bool
  position: XY
  id: int

  @staticmethod
  def from_json(node_data):

    return Node(
      reward=node_data.get("reward") == 1,
      position=XY(
        x=node_data.get("X"),
        y=node_data.get("Y")
      ),
      id=node_data.get("ID")
    )


@dataclass
class Edge:
  source: int | str
  target: int

  @staticmethod
  def from_json(edge_data):
     return Edge(
      source=edge_data.get("SOURCE"),
      target=edge_data.get("TARGET")
    )

@dataclass
class Map:
  size: XY
  start_node: int
  total_rewards_points: int
  nodes: List[Node]
  edges: List[Edge]
  depth_id: int
  reward_node_ids: List[int]
  optimal_path: List[int] | None = None
  optimal_node_mapping: Dict[int, int] | None = None

  @staticmethod
  def from_json(data: Dict[str, Any]):

    map_instance = Map(
      size=XY(
        x=data.get("sizeX"),
        y=data.get("sizeY")
      ),
      depth_id=data.get("DEPTH_ID"),
      start_node=data.get("start"),
      total_rewards_points=data.get("totalPoints"),
      nodes=[Node.from_json(n) for n in data.get("nodes")],
      edges=[Edge.from_json(e) for e in data.get("links")],
      reward_node_ids=[node.get("ID") for node in data.get("nodes") if node.get("reward") == 1],
      optimal_path=data.get("optimal_path"),
      optimal_node_mapping={k: v for k, v in (data.get("optimal_node_mapping") or {}).items()}
    )
  
    return map_instance

  def to_json(self) -> Dict[str, Any]:
    return {
      "sizeX": self.size.x,
      "sizeY": self.size.y,
      "DEPTH_ID": self.depth_id,
      "start": self.start_node,
      "totalPoints": self.total_rewards_points,
      "nodes": [
        {"ID": n.id, "X": n.position.x, "Y": n.position.y, "reward": 1 if n.reward else 0}
        for n in self.nodes
      ],
      "links": [
        {"SOURCE": e.source, "TARGET": e.target}
        for e in self.edges
      ],
      "reward_node_ids": self.reward_node_ids,
      **({"optimal_path": self.optimal_path} if self.optimal_path is not None else {}),
      **({"optimal_node_mapping": self.optimal_node_mapping} if self.optimal_node_mapping is not None else {}),
    }
  
  def to_nx(self) -> nx.DiGraph:
    G = nx.Graph()

    for node in self.nodes:
        G.add_node(node.id, position=node.position, reward=node.reward)

    for edge in self.edges:
        G.add_edge(edge.source, edge.target)

    return G