from typing import Any, Dict, List, Optional
import networkx as nx
import torch
from torch_geometric.data import Data
from .base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of the Scene Graph using NetworkX.
    Manages objects and relations, and handles conversion to GNN-ready formats.
    """

    def __init__(self):
        super().__init__()
        # We can maintain a mapping from obj_id to integer index for the GNN
        self.node_to_idx = {}
        self.idx_to_node = {}

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Attributes should ideally include:
        - position: [x, y, z]
        - velocity: [vx, vy, vz]
        - radius: float
        - mass: float
        - orientation: [w, x, y, z] (quaternion)
        - color: [r, g, b]
        """
        if obj_id not in self.node_to_idx:
            idx = len(self.node_to_idx)
            self.node_to_idx[obj_id] = idx
            self.idx_to_node[idx] = obj_id

        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        relation_type can be encoded as an integer or one-hot vector later.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object.
        Constructs node features (x) and edge indices (edge_index).
        """
        if not self.graph.nodes:
            return Data()

        # Collect node features
        # Expected order: pos(3), vel(3), radius(1), mass(1), rot(4), color(3) -> Total 15
        node_features = []

        # Sort by index to ensure consistency
        sorted_nodes = sorted(self.node_to_idx.items(), key=lambda item: item[1])

        for obj_id, idx in sorted_nodes:
            attrs = self.graph.nodes[obj_id]
            # Helper to get tensor from list/val safely
            def get_tensor(key, default):
                val = attrs.get(key, default)
                if isinstance(val, (int, float)):
                    return [val]
                return val

            # Construct feature vector
            # We assume reasonable defaults if missing, but typically should be provided
            pos = get_tensor('position', [0.0, 0.0, 0.0])
            vel = get_tensor('velocity', [0.0, 0.0, 0.0])
            rad = get_tensor('radius', [1.0])
            mass = get_tensor('mass', [1.0])
            rot = get_tensor('orientation', [1.0, 0.0, 0.0, 0.0]) # Identity quaternion
            color = get_tensor('color', [0.5, 0.5, 0.5]) # Gray

            feature_vec = pos + vel + rad + mass + rot + color
            node_features.append(feature_vec)

        x = torch.tensor(node_features, dtype=torch.float)

        # Collect edge indices
        edge_indices = []
        edge_attrs = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = self.node_to_idx[u]
            dst_idx = self.node_to_idx[v]
            edge_indices.append([src_idx, dst_idx])

            # Simple encoding for relation type (placeholder)
            # In real system, this might be a one-hot or embedding lookup
            # For now, we'll try to use 'weight' if present, else 1.0
            weight = data.get('weight', 1.0)
            # Relation type is string, maybe hash it or ignore for this basic version?
            # Let's just use weight for now to keep it numeric
            edge_attrs.append([weight])

        if edge_indices:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 1), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
