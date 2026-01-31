import networkx as nx
import torch
from torch_geometric.data import Data
from src.scene.base import BaseSceneGraph
from typing import Dict, Any, List

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of Scene Graph using NetworkX and PyTorch Geometric.
    """
    def __init__(self):
        super().__init__()
        # Mapping for relation types to integers
        self.relation_map = {'collision': 0, 'attachment': 1, 'proximity': 2}

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Attributes should ideally include: position, velocity, radius, mass, color.
        """
        # Set defaults if missing
        defaults = {
            'position': [0.0, 0.0, 0.0],
            'velocity': [0.0, 0.0, 0.0],
            'radius': 1.0,
            'mass': 1.0,
            'orientation': [0.0, 0.0, 0.0, 1.0], # Quaternion
            'color': [1.0, 1.0, 1.0]
        }
        # Shallow copy to avoid modifying original dict
        attrs = attributes.copy()
        for k, v in defaults.items():
            if k not in attrs:
                attrs[k] = v

        self.graph.add_node(obj_id, **attrs)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        if attributes is None:
            attributes = {}
        # Shallow copy
        attrs = attributes.copy()
        attrs['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attrs)

    def to_torch_geometric(self) -> Data:
        """
        Convert to PyTorch Geometric Data object.
        Nodes are sorted by ID to ensure consistent ordering.
        """
        if self.graph.number_of_nodes() == 0:
            return Data(x=torch.zeros(0, 15), edge_index=torch.empty((2, 0), dtype=torch.long), edge_attr=torch.empty((0, 2), dtype=torch.float))

        # Sort nodes to ensure deterministic mapping
        sorted_nodes = sorted(self.graph.nodes(data=True), key=lambda x: x[0])
        node_id_to_idx = {node_id: idx for idx, (node_id, _) in enumerate(sorted_nodes)}

        # Build node features
        # [pos(3), vel(3), radius(1), mass(1), orientation(4), color(3)] = 15 dims
        x_list = []
        for _, attrs in sorted_nodes:
            # Helper to ensure list format
            def to_list(v): return list(v) if hasattr(v, '__iter__') else [v]

            vec = (
                to_list(attrs.get('position', [0,0,0])) +
                to_list(attrs.get('velocity', [0,0,0])) +
                [attrs.get('radius', 1.0)] +
                [attrs.get('mass', 1.0)] +
                to_list(attrs.get('orientation', [0,0,0,1])) +
                to_list(attrs.get('color', [1,1,1]))
            )
            x_list.append(vec)

        x = torch.tensor(x_list, dtype=torch.float)

        # Build edges
        edge_index_list = []
        edge_attr_list = []

        for u, v, attrs in self.graph.edges(data=True):
            if u in node_id_to_idx and v in node_id_to_idx:
                edge_index_list.append([node_id_to_idx[u], node_id_to_idx[v]])

                rel_type_str = attrs.get('relation_type', 'proximity')
                rel_type_int = self.relation_map.get(rel_type_str, 2)
                weight = attrs.get('weight', 1.0)

                edge_attr_list.append([rel_type_int, weight])

        if len(edge_index_list) > 0:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
