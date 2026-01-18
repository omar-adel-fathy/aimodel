from typing import Any, Dict, List, Optional
import networkx as nx
import torch
from torch_geometric.data import Data
from .base import BaseSceneGraph
import numpy as np

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of the Scene Graph using NetworkX and PyTorch Geometric.
    """

    def __init__(self):
        super().__init__()
        # We can define a mapping for object types to integers if needed
        self.object_type_map = {}
        self.relation_type_map = {}

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.

        Args:
            obj_id: Unique identifier for the object.
            attributes: Dictionary of attributes. expected keys: 'position', 'velocity', 'type', 'embedding' etc.
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.

        Args:
            source_id: ID of source object.
            target_id: ID of target object.
            relation_type: Type of relation (e.g., "collision", "joint").
            attributes: Additional attributes for the edge.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object.

        Returns:
            data: torch_geometric.data.Data object with:
                - x: Node features (matrix)
                - edge_index: Graph connectivity (COO format)
                - edge_attr: Edge features
                - pos: Node positions (if 'position' attribute exists)
        """
        # Mapping from node ID to index
        node_ids = list(self.graph.nodes)
        node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}

        # 1. Node Features
        # We need to standardize features to a tensor.
        # For simplicity, let's assume 'position' (3), 'velocity' (3), 'radius' (1), 'mass' (1), 'orientation' (4), 'color' (3)
        # Total 15 dims. If missing, we pad with zeros.

        num_nodes = len(node_ids)
        feature_dim = 15
        x = torch.zeros((num_nodes, feature_dim), dtype=torch.float)

        for idx, node_id in enumerate(node_ids):
            attrs = self.graph.nodes[node_id]

            # Position (indices 0-2)
            if 'position' in attrs:
                x[idx, 0:3] = torch.tensor(attrs['position'])

            # Velocity (indices 3-5)
            if 'velocity' in attrs:
                x[idx, 3:6] = torch.tensor(attrs['velocity'])

            # Radius (index 6)
            if 'radius' in attrs:
                x[idx, 6] = attrs['radius']

            # Mass (index 7)
            if 'mass' in attrs:
                x[idx, 7] = attrs['mass']

            # Orientation (Quaternion) (indices 8-11)
            if 'orientation' in attrs:
                x[idx, 8:12] = torch.tensor(attrs['orientation'])

            # Color (indices 12-14)
            if 'color' in attrs:
                x[idx, 12:15] = torch.tensor(attrs['color'])

        # 2. Edge Index and Attributes
        edges = list(self.graph.edges(data=True))
        if len(edges) > 0:
            edge_index = torch.zeros((2, len(edges)), dtype=torch.long)
            edge_attr = [] # Define dimensionality based on needs. Let's say 2 dims: [type_encoding, weight]

            for idx, (src, dst, data) in enumerate(edges):
                edge_index[0, idx] = node_to_idx[src]
                edge_index[1, idx] = node_to_idx[dst]

                # Simple edge encoding
                rel_type_hash = hash(data.get('relation_type', 'default')) % 100 # Simple hashing for now
                weight = data.get('weight', 1.0)
                edge_attr.append([rel_type_hash, weight])

            edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        # Explicit pos attribute is helpful for some GNN layers
        if 'position' in self.graph.nodes[node_ids[0]]: # check first node as heuristic
             data.pos = x[:, 0:3]

        return data
