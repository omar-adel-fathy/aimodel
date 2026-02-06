import networkx as nx
import torch
from torch_geometric.data import Data
from typing import Dict, Any, List
from .base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of Scene Graph using NetworkX.
    """
    def __init__(self):
        super().__init__()
        # Map relation types to integers
        self.relation_map = {
            'collision': 0,
            'attachment': 1,
            'proximity': 2
        }

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object node with attributes.
        Expected attributes: pos (3), vel (3), radius (1), mass (1), orientation (4), color (3)
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a directed edge representing a relationship.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert to PyTorch Geometric Data object.
        """
        # Node features
        x_list = []
        node_mapping = {node: i for i, node in enumerate(self.graph.nodes())}

        for node in self.graph.nodes():
            attrs = self.graph.nodes[node]
            # Construct feature vector: [pos(3), vel(3), radius(1), mass(1), orientation(4), color(3)] -> 15 dims
            # Use defaults if missing
            pos = list(attrs.get('pos', [0.0, 0.0, 0.0]))
            vel = list(attrs.get('vel', [0.0, 0.0, 0.0]))
            radius = [float(attrs.get('radius', 1.0))]
            mass = [float(attrs.get('mass', 1.0))]
            orientation = list(attrs.get('orientation', [1.0, 0.0, 0.0, 0.0])) # w, x, y, z
            color = list(attrs.get('color', [0.5, 0.5, 0.5])) # RGB

            feature = pos + vel + radius + mass + orientation + color
            x_list.append(feature)

        if not x_list:
            return Data(x=torch.zeros(0, 15), edge_index=torch.zeros(2, 0, dtype=torch.long))

        x = torch.tensor(x_list, dtype=torch.float)

        # Edge indices and attributes
        edge_index_list = []
        edge_attr_list = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = node_mapping[u]
            tgt_idx = node_mapping[v]
            edge_index_list.append([src_idx, tgt_idx])

            rel_type = data.get('relation_type', 'proximity')
            rel_idx = self.relation_map.get(rel_type, 2)
            # Edge attr: [relation_type, weight]
            weight = float(data.get('weight', 1.0))
            edge_attr_list.append([float(rel_idx), weight])

        if not edge_index_list:
            edge_index = torch.zeros(2, 0, dtype=torch.long)
            edge_attr = torch.zeros(0, 2, dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
