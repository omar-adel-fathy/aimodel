import networkx as nx
import torch
from torch_geometric.data import Data
from .base import BaseSceneGraph
from typing import Dict, Any, List

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of Scene Graph using NetworkX.
    Encodes object states and relations into PyTorch Geometric format.
    """
    RELATION_MAP = {
        'collision': 0,
        'attachment': 1,
        'proximity': 2
    }

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Expected attributes: pos (3), vel (3), radius (1), mass (1), orientation (4), color (3)
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        # Default weight
        if 'weight' not in attributes:
            attributes['weight'] = 1.0
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object.

        Node features (x) - 15 dims:
        Position [0:3], Velocity [3:6], Radius [6], Mass [7], Orientation [8:12], Color [12:15]

        Edge attributes (edge_attr) - 2 dims:
        [RelationTypeIndex, Weight]
        """
        # Sort nodes to ensure consistent ordering
        nodes = sorted(list(self.graph.nodes(data=True)), key=lambda x: x[0])
        node_indices = {node[0]: i for i, node in enumerate(nodes)}

        # Build node features
        x_list = []
        for _, data in nodes:

            def get_f(key, default, length):
                val = data.get(key, default)
                if not isinstance(val, (list, tuple, torch.Tensor)):
                    val = [val]
                # If torch tensor, tolist()
                if hasattr(val, 'tolist'):
                    val = val.tolist()

                if len(val) < length:
                    val = val + [0.0] * (length - len(val))
                return val[:length]

            pos = get_f('pos', [0.0]*3, 3)
            vel = get_f('vel', [0.0]*3, 3)
            radius = get_f('radius', [1.0], 1)
            mass = get_f('mass', [1.0], 1)
            ori = get_f('orientation', [0.0, 0.0, 0.0, 1.0], 4)
            color = get_f('color', [0.5, 0.5, 0.5], 3)

            feature = pos + vel + radius + mass + ori + color
            x_list.append(feature)

        if not x_list:
            x = torch.empty((0, 15), dtype=torch.float)
        else:
            x = torch.tensor(x_list, dtype=torch.float)

        # Build edges
        edge_indices = []
        edge_attrs = []

        for u, v, data in self.graph.edges(data=True):
            if u in node_indices and v in node_indices:
                src_idx = node_indices[u]
                dst_idx = node_indices[v]
                edge_indices.append([src_idx, dst_idx])

                rel_type = data.get('relation_type', 'proximity')
                rel_idx = self.RELATION_MAP.get(rel_type, 2)
                weight = data.get('weight', 1.0)

                edge_attrs.append([float(rel_idx), float(weight)])

        if not edge_indices:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
