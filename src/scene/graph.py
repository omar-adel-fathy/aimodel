import networkx as nx
import torch
from torch_geometric.data import Data
from .base import BaseSceneGraph
from typing import Dict, Any, List

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of Scene Graph using NetworkX and PyTorch Geometric.
    """

    def __init__(self):
        super().__init__()
        # Node attribute schema: pos(3), vel(3), radius(1), mass(1), rot(4), color(3) -> Total 15
        self.node_attr_order = ['pos', 'vel', 'radius', 'mass', 'rot', 'color']
        self.default_attrs = {
            'pos': [0.0, 0.0, 0.0],
            'vel': [0.0, 0.0, 0.0],
            'radius': 1.0,
            'mass': 1.0,
            'rot': [1.0, 0.0, 0.0, 0.0], # Quaternion w, x, y, z
            'color': [1.0, 1.0, 1.0]
        }

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        """
        # Merge with defaults
        node_attrs = self.default_attrs.copy()
        node_attrs.update(attributes)
        self.graph.add_node(obj_id, **node_attrs)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        if attributes is None:
            attributes = {}

        # We can encode relation_type as an integer if we have a mapping.
        # For now, let's assume 'weight' is in attributes or default to 1.0.
        edge_attrs = {'weight': 1.0, 'type': relation_type}
        edge_attrs.update(attributes)

        self.graph.add_edge(source_id, target_id, **edge_attrs)

    def _encode_node_features(self, node_data: Dict[str, Any]) -> List[float]:
        """
        Helper to flatten node attributes into a feature vector.
        """
        feature = []
        for key in self.node_attr_order:
            val = node_data.get(key, self.default_attrs[key])
            if isinstance(val, (list, tuple)):
                feature.extend(val)
            else:
                feature.append(float(val))
        return feature

    def _encode_edge_features(self, edge_data: Dict[str, Any]) -> List[float]:
        """
        Helper to flatten edge attributes into a feature vector.
        """
        # Schema: type_hash(1), weight(1) -> Total 2
        # Simple hash for type for now, strictly numeric is needed for tensor.
        # ideally we should have a global registry of relation types.
        # For this implementation, we rely on 'type_id' if present, else hash.

        r_type = edge_data.get('type', 'generic')
        if 'type_id' in edge_data:
            type_val = float(edge_data['type_id'])
        else:
            # Simple deterministic hash for demo purposes
            type_val = float(hash(r_type) % 100)

        weight = float(edge_data.get('weight', 1.0))
        return [type_val, weight]

    def to_torch_geometric(self) -> Data:
        """
        Convert to PyTorch Geometric Data object.
        """
        if self.graph.number_of_nodes() == 0:
            return Data()

        # Create mapping from node_id to index
        node_mapping = {node: i for i, node in enumerate(self.graph.nodes())}

        # Node Features (x)
        x_list = []
        for node in self.graph.nodes():
            node_data = self.graph.nodes[node]
            x_list.append(self._encode_node_features(node_data))

        x = torch.tensor(x_list, dtype=torch.float)

        # Edge Index and Edge Attributes
        edge_index_list = []
        edge_attr_list = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = node_mapping[u]
            dst_idx = node_mapping[v]
            edge_index_list.append([src_idx, dst_idx])
            edge_attr_list.append(self._encode_edge_features(data))

        if len(edge_index_list) > 0:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
