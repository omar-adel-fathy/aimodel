import networkx as nx
import torch
from torch_geometric.data import Data
from typing import Any, Dict, List
import numpy as np

from .base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of the Scene Graph using NetworkX and PyTorch Geometric.
    """

    def __init__(self):
        super().__init__()
        # self.graph is initialized in BaseSceneGraph

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Attributes should ideally include: position, velocity, radius, mass, orientation, color.
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: int, weight: float = 1.0, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        relation_type should be an integer for encoding.
        weight is used by GNN.
        """
        attr = attributes.copy() if attributes else {}
        attr['relation_type'] = relation_type
        attr['weight'] = weight
        self.graph.add_edge(source_id, target_id, **attr)

    def _get_node_feature_vector(self, attr: Dict[str, Any]) -> List[float]:
        """
        Construct the 15-dimensional feature vector from node attributes.
        Layout: Position [0:3], Velocity [3:6], Radius [6], Mass [7], Orientation [8:12], Color [12:15].
        """
        # Defaults
        pos = attr.get('position', [0.0, 0.0, 0.0])
        vel = attr.get('velocity', [0.0, 0.0, 0.0])
        rad = attr.get('radius', 1.0)
        mass = attr.get('mass', 1.0)
        # Orientation: assume quaternion [x, y, z, w] or similar. Default identity.
        orn = attr.get('orientation', [0.0, 0.0, 0.0, 1.0])
        # Color: RGB [0, 1]
        col = attr.get('color', [0.5, 0.5, 0.5])

        # Flatten if they are numpy arrays
        def to_list(x):
            if hasattr(x, 'tolist'): return x.tolist()
            return x

        feature = []
        feature.extend(to_list(pos))      # 3
        feature.extend(to_list(vel))      # 3
        feature.append(float(rad))        # 1
        feature.append(float(mass))       # 1
        feature.extend(to_list(orn))      # 4
        feature.extend(to_list(col))      # 3

        # Ensure length is 15. Pad or truncate if necessary (though we aim for correctness).
        if len(feature) < 15:
            feature.extend([0.0] * (15 - len(feature)))
        elif len(feature) > 15:
            feature = feature[:15]

        return feature

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object.
        """
        # Map node IDs to integers
        node_ids = list(self.graph.nodes())
        node_mapping = {node_id: i for i, node_id in enumerate(node_ids)}

        # Node features
        x_list = []
        for node_id in node_ids:
            attr = self.graph.nodes[node_id]
            x_list.append(self._get_node_feature_vector(attr))

        if x_list:
            x = torch.tensor(x_list, dtype=torch.float)
        else:
            x = torch.empty((0, 15), dtype=torch.float)

        # Edge indices and attributes
        edge_index_list = []
        edge_attr_list = []

        for u, v, data in self.graph.edges(data=True):
            src = node_mapping[u]
            dst = node_mapping[v]
            edge_index_list.append([src, dst])

            # Edge attr: [relation_type, weight]
            rel_type = data.get('relation_type', 0)
            weight = data.get('weight', 1.0)
            edge_attr_list.append([float(rel_type), float(weight)])

        if edge_index_list:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
