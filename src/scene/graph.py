import networkx as nx
import torch
from torch_geometric.data import Data
from typing import Any, Dict, List, Optional
from .base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of Scene Graph using NetworkX and PyTorch Geometric.
    """
    def __init__(self):
        super().__init__()
        # Node features order: [pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, radius, mass, q_w, q_x, q_y, q_z, r, g, b]
        # Total 15 dims
        self.node_attr_names = [
            'pos', 'vel', 'radius', 'mass', 'orientation', 'color'
        ]

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object node with physics and visual attributes.
        Required attributes: pos (3), vel (3), radius (1), mass (1), orientation (4), color (3)
        """
        # Validate attributes (basic check)
        required = ['pos', 'vel', 'radius', 'mass', 'orientation', 'color']
        for r in required:
            if r not in attributes:
                raise ValueError(f"Missing attribute {r} for object {obj_id}")

        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a directed edge representing a relation.
        relation_type should be encoded or stored.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert to PyTorch Geometric Data object.
        Nodes are sorted by ID to ensure deterministic order.
        """
        if self.graph.number_of_nodes() == 0:
            return Data()

        sorted_nodes = sorted(self.graph.nodes(data=True), key=lambda x: x[0])
        node_map = {name: i for i, (name, _) in enumerate(sorted_nodes)}

        # Construct Node Features Matrix (X)
        features = []
        for _, data in sorted_nodes:
            # Flatten attributes into a single vector
            # Assuming inputs are lists or tensors
            f = []
            # Pos (3)
            f.extend(data['pos'])
            # Vel (3)
            f.extend(data['vel'])
            # Radius (1)
            f.append(data['radius'])
            # Mass (1)
            f.append(data['mass'])
            # Orientation (4)
            f.extend(data['orientation'])
            # Color (3)
            f.extend(data['color'])

            features.append(f)

        x = torch.tensor(features, dtype=torch.float)

        # Construct Edge Index and Attributes
        edge_indices = []
        edge_attrs = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = node_map[u]
            dst_idx = node_map[v]
            edge_indices.append([src_idx, dst_idx])

            # Simple encoding for relation type?
            # For now, let's assume 'weight' or numerical relation_type is provided or default to 1.
            # If relation_type is string, we might need a mapping.
            # Let's assume the user provides a numeric 'weight' or we create a dummy one.
            w = data.get('weight', 1.0)
            # Relation type encoding could be added here if we had a schema.
            # Let's make edge attr 2D: [relation_type_id, weight]
            # Hashing string to int for simple unique id, or just 0 if not numeric.
            rel_type = data.get('relation_type', 0)
            if isinstance(rel_type, str):
                rel_type = abs(hash(rel_type)) % 100 # Dummy hash encoding

            edge_attrs.append([float(rel_type), float(w)])

        if len(edge_indices) > 0:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
