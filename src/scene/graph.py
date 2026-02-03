from typing import Any, Dict, List
import networkx as nx
import torch
from torch_geometric.data import Data
from .base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of Scene Graph using NetworkX.
    """

    def __init__(self):
        super().__init__()
        # Mapping relation types to integers
        self.relation_map = {
            'collision': 0,
            'attachment': 1,
            'proximity': 2
        }

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Attributes expected: position, velocity, radius, mass, orientation, color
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
        Assumes node attributes are numeric and can be concatenated.
        """
        nodes = list(self.graph.nodes(data=True))
        if not nodes:
             return Data(x=torch.empty((0, 15)), edge_index=torch.empty((2, 0), dtype=torch.long))

        # Define feature order
        # Pos(3) + Vel(3) + Radius(1) + Mass(1) + Orientation(4) + Color(3) = 15
        node_features = []
        node_mapping = {node_id: i for i, (node_id, _) in enumerate(nodes)}

        for _, data in nodes:
            # Default values if missing
            pos = data.get('position', [0.0, 0.0, 0.0])
            vel = data.get('velocity', [0.0, 0.0, 0.0])
            radius = [data.get('radius', 1.0)]
            mass = [data.get('mass', 1.0)]
            orient = data.get('orientation', [0.0, 0.0, 0.0, 1.0]) # Quaternion
            color = data.get('color', [1.0, 1.0, 1.0]) # RGB

            feature = pos + vel + radius + mass + orient + color
            node_features.append(feature)

        x = torch.tensor(node_features, dtype=torch.float)

        edge_index = []
        edge_attr = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = node_mapping[u]
            dst_idx = node_mapping[v]
            edge_index.append([src_idx, dst_idx])

            rel_type = self.relation_map.get(data.get('relation_type', 'proximity'), 2)
            # Edge attr: [relation_type, weight]
            weight = data.get('weight', 1.0)
            edge_attr.append([float(rel_type), float(weight)])

        if edge_index:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
