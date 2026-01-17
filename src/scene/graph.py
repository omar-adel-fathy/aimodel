from typing import Any, Dict, List, Optional
import networkx as nx
import torch
from torch_geometric.data import Data
import numpy as np
from .base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of the Scene Graph using NetworkX.
    Manages objects and relations and converts them to PyTorch Geometric Data.
    """

    def __init__(self):
        super().__init__()
        # Define expected feature sizes for validation/normalization
        self.node_feature_dim = 15  # 3 pos, 3 vel, 1 rad, 1 mass, 4 quat, 3 rgb
        self.edge_feature_dim = 2   # 1 type, 1 weight

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.

        Expected attributes keys for full GNN compatibility:
        - position: [x, y, z]
        - velocity: [vx, vy, vz]
        - radius: float
        - mass: float
        - orientation: [x, y, z, w] (quaternion)
        - color: [r, g, b]
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: int, weight: float = 1.0):
        """
        Add a relationship between two objects.

        Args:
            source_id: ID of the source object.
            target_id: ID of the target object.
            relation_type: Integer representing the type of relation.
            weight: Strength of the relation.
        """
        self.graph.add_edge(source_id, target_id, relation_type=relation_type, weight=weight)

    def _get_node_feature_vector(self, data: Dict[str, Any]) -> List[float]:
        """Helper to flatten node attributes into a vector."""
        # Defaults if missing
        pos = data.get('position', [0.0, 0.0, 0.0])
        vel = data.get('velocity', [0.0, 0.0, 0.0])
        rad = [data.get('radius', 1.0)]
        mass = [data.get('mass', 1.0)]
        ori = data.get('orientation', [0.0, 0.0, 0.0, 1.0])
        col = data.get('color', [0.5, 0.5, 0.5])

        # Flatten
        return list(pos) + list(vel) + rad + mass + list(ori) + list(col)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object.
        Nodes are sorted by ID to ensure deterministic ordering.
        """
        if self.graph.number_of_nodes() == 0:
            return Data()

        # Sort nodes to ensure consistent ordering
        sorted_nodes = sorted(self.graph.nodes(data=True), key=lambda x: x[0])
        node_ids = {node_id: i for i, (node_id, _) in enumerate(sorted_nodes)}

        # Construct node features (x)
        x_list = []
        for _, data in sorted_nodes:
            features = self._get_node_feature_vector(data)
            x_list.append(features)

        x = torch.tensor(x_list, dtype=torch.float)

        # Construct edge index and edge attributes
        edge_index_list = []
        edge_attr_list = []

        for u, v, data in self.graph.edges(data=True):
            if u in node_ids and v in node_ids:
                src_idx = node_ids[u]
                dst_idx = node_ids[v]
                edge_index_list.append([src_idx, dst_idx])

                # Edge features: [relation_type, weight]
                r_type = data.get('relation_type', 0)
                weight = data.get('weight', 1.0)
                edge_attr_list.append([float(r_type), float(weight)])

        if len(edge_index_list) > 0:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, self.edge_feature_dim), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
