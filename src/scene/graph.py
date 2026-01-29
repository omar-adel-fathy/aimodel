from typing import Any, Dict, List
import networkx as nx
import torch
from torch_geometric.data import Data
from src.scene.base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of the Scene Graph using NetworkX.
    """

    def __init__(self):
        super().__init__()
        # Map relation types to integers for encoding
        self.relation_map = {"collision": 0, "attachment": 1, "proximity": 2}

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object.
        """
        # Node features
        # Assuming a fixed schema for simplicity:
        # [pos(3), vel(3), radius(1), mass(1), orientation(4), color(3)] = 15 dims
        nodes = list(self.graph.nodes(data=True))
        if not nodes:
            return Data(x=torch.zeros(0, 15), edge_index=torch.zeros(2, 0, dtype=torch.long))

        # Sort nodes by ID to ensure consistent ordering
        nodes.sort(key=lambda x: x[0])
        node_id_map = {n[0]: i for i, n in enumerate(nodes)}

        node_features = []
        for _, data in nodes:
            pos = data.get('position', [0, 0, 0])
            vel = data.get('velocity', [0, 0, 0])
            rad = [data.get('radius', 1.0)]
            mass = [data.get('mass', 1.0)]
            ori = data.get('orientation', [0, 0, 0, 1]) # quaternion
            color = data.get('color', [1, 1, 1]) # rgb

            feature = pos + vel + rad + mass + ori + color
            node_features.append(feature)

        x = torch.tensor(node_features, dtype=torch.float)

        # Edge index and attributes
        edge_index = []
        edge_attr = []

        for u, v, data in self.graph.edges(data=True):
            if u in node_id_map and v in node_id_map:
                src_idx = node_id_map[u]
                dst_idx = node_id_map[v]
                edge_index.append([src_idx, dst_idx])

                rel_type_str = data.get('relation_type', 'proximity')
                rel_type = self.relation_map.get(rel_type_str, 0)
                weight = data.get('weight', 1.0)

                # Edge attr: [type, weight]
                edge_attr.append([rel_type, weight])

        if edge_index:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
