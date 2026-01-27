import networkx as nx
import torch
from typing import Dict, Any, List, Optional
from src.scene.base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of Scene Graph using NetworkX and PyTorch Geometric.
    """
    def __init__(self):
        super().__init__()
        # self.graph is initialized in base as nx.DiGraph()

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.

        Args:
            obj_id: Unique identifier for the object.
            attributes: Dictionary of object properties.
                        Standard keys: 'pos' (3), 'vel' (3), 'radius' (1),
                        'mass' (1), 'orientation' (4), 'color' (3).
        """
        # Ensure default attributes
        defaults = {
            'pos': [0.0, 0.0, 0.0],
            'vel': [0.0, 0.0, 0.0],
            'radius': 1.0,
            'mass': 1.0,
            'orientation': [1.0, 0.0, 0.0, 0.0], # Quaternion (w, x, y, z)
            'color': [1.0, 1.0, 1.0]
        }

        # Merge defaults
        node_attrs = defaults.copy()
        node_attrs.update(attributes)

        self.graph.add_node(obj_id, **node_attrs)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Any:
        """
        Convert to PyTorch Geometric Data object.
        """
        try:
            from torch_geometric.data import Data
        except ImportError:
            raise ImportError("torch_geometric is required for to_torch_geometric")

        # Extract node features
        # Fixed order: pos (3), vel (3), radius (1), mass (1), orientation (4), color (3) -> 15 dims
        nodes = list(self.graph.nodes(data=True))
        node_to_idx = {node_id: i for i, (node_id, _) in enumerate(nodes)}

        x_list = []
        for _, data in nodes:
            # Helper to safely get list/tensor
            def get_tensor(key, length):
                val = data.get(key)
                if val is None:
                    return [0.0] * length
                if isinstance(val, torch.Tensor):
                    return val.tolist()
                if isinstance(val, list):
                    return val
                return [val] * length # Fallback for single values

            pos = get_tensor('pos', 3)
            vel = get_tensor('vel', 3)
            rad = [float(data.get('radius', 1.0))]
            mass = [float(data.get('mass', 1.0))]
            orient = get_tensor('orientation', 4)
            color = get_tensor('color', 3)

            feat = pos + vel + rad + mass + orient + color
            x_list.append(feat)

        if not x_list:
            x = torch.empty((0, 15), dtype=torch.float)
        else:
            x = torch.tensor(x_list, dtype=torch.float)

        # Extract edge indices and attributes
        edge_index = []
        edge_attr = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = node_to_idx[u]
            dst_idx = node_to_idx[v]
            edge_index.append([src_idx, dst_idx])

            # Simple edge attr: [relation_type_hash/id, weight]
            # Just placeholder for now
            w = float(data.get('weight', 1.0))
            # Arbitrary encoding for relation type
            rel_type = data.get('relation_type', 'generic')
            rel_val = 1.0 # Placeholder

            edge_attr.append([rel_val, w])

        if not edge_index:
             edge_index = torch.empty((2, 0), dtype=torch.long)
             edge_attr = torch.empty((0, 2), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr, dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
