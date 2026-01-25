import networkx as nx
import torch
from torch_geometric.data import Data
from .base import BaseSceneGraph
from typing import Dict, Any, List
import numpy as np

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of Scene Graph using NetworkX.
    Handles storage of objects and relations, and conversion to PyTorch Geometric format.
    """
    def __init__(self):
        super().__init__()

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Attributes should ideally contain: pos, vel, radius, mass, orientation, color.
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        attr = attributes or {}
        attr['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attr)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object.
        Nodes: 15 dims [pos(3), vel(3), radius(1), mass(1), orientation(4), color(3)]
        Edges: 2 dims [relation_type(1), weight(1)]
        """
        # Create a mapping from node ID to index
        nodes = list(self.graph.nodes(data=True))
        if not nodes:
             # Return empty data structure if no nodes
            return Data(x=torch.empty((0, 15)), edge_index=torch.empty((2, 0), dtype=torch.long), edge_attr=torch.empty((0, 2)))

        node_to_idx = {node_id: i for i, (node_id, _) in enumerate(nodes)}

        # Build node features
        x_list = []
        for _, data in nodes:
            # Extract features with defaults if missing, ensuring consistent dimensionality
            pos = data.get('pos', [0.0, 0.0, 0.0])
            vel = data.get('vel', [0.0, 0.0, 0.0])
            radius = [data.get('radius', 1.0)]
            mass = [data.get('mass', 1.0)]
            orientation = data.get('orientation', [0.0, 0.0, 0.0, 1.0]) # quaternion
            color = data.get('color', [1.0, 1.0, 1.0]) # RGB

            # Helper to ensure correct shape/type
            def ensure_list(val, expected_len):
                arr = np.array(val).flatten()
                if len(arr) < expected_len:
                    arr = np.pad(arr, (0, expected_len - len(arr)))
                elif len(arr) > expected_len:
                    arr = arr[:expected_len]
                return arr

            features = np.concatenate([
                ensure_list(pos, 3),
                ensure_list(vel, 3),
                ensure_list(radius, 1),
                ensure_list(mass, 1),
                ensure_list(orientation, 4),
                ensure_list(color, 3)
            ])
            x_list.append(features)

        x = torch.tensor(np.array(x_list), dtype=torch.float)

        # Build edge index and attributes
        edge_index = []
        edge_attr_list = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = node_to_idx[u]
            dst_idx = node_to_idx[v]
            edge_index.append([src_idx, dst_idx])

            # Edge attributes: relation_type (encoded), weight
            rel_type = data.get('relation_type', 0)

            # Simple numeric conversion for relation type
            val_rel = 0.0
            if isinstance(rel_type, (int, float)):
                val_rel = float(rel_type)
            else:
                 # Simple hash-based mapping for demo purposes
                val_rel = float(hash(str(rel_type)) % 100)

            weight = data.get('weight', 1.0)

            edge_attr_list.append([val_rel, float(weight)])

        if edge_index:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
