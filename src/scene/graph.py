import networkx as nx
import torch
from torch_geometric.data import Data
from typing import Any, Dict
from src.scene.base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of Scene Graph using NetworkX.
    """

    RELATION_MAP = {
        'collision': 0,
        'attachment': 1,
        'proximity': 2
    }

    def __init__(self):
        super().__init__()
        self.node_feature_dim = 15

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Attributes expected: position (3), velocity (3), radius (1), mass (1), orientation (4), color (3).
        If 'feature_vector' is provided directly, it is used.
        """
        if 'feature_vector' in attributes:
            self.graph.add_node(obj_id, x=attributes['feature_vector'])
        else:
            # Construct feature vector from components
            # Defaults to zeros if missing
            pos = attributes.get('position', [0, 0, 0])
            vel = attributes.get('velocity', [0, 0, 0])
            rad = [attributes.get('radius', 1.0)]
            mass = [attributes.get('mass', 1.0)]
            ori = attributes.get('orientation', [0, 0, 0, 1]) # Quaternion
            col = attributes.get('color', [1, 1, 1]) # RGB

            features = pos + vel + rad + mass + ori + col
            # Ensure it's a list of floats
            features = [float(f) for f in features]

            if len(features) != self.node_feature_dim:
                # Pad or truncate if necessary, but warn/error ideally.
                # For now, let's just assert or handle gracefully.
                pass

            self.graph.add_node(obj_id, x=features)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        if attributes is None:
            attributes = {}

        rel_code = self.RELATION_MAP.get(relation_type, -1)
        attributes['relation_type'] = rel_code
        # We can add edge weight or other features here
        weight = attributes.get('weight', 1.0)
        attributes['weight'] = weight

        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric Data object.
        """
        if self.graph.number_of_nodes() == 0:
             return Data(x=torch.zeros(0, self.node_feature_dim), edge_index=torch.zeros(2, 0, dtype=torch.long))

        # Node features
        # Ensure consistent ordering
        nodes = list(self.graph.nodes(data=True))
        node_to_idx = {node_id: i for i, (node_id, _) in enumerate(nodes)}

        x = [data['x'] for _, data in nodes]
        x = torch.tensor(x, dtype=torch.float)

        # Edges
        edge_index = []
        edge_attr = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = node_to_idx[u]
            dst_idx = node_to_idx[v]
            edge_index.append([src_idx, dst_idx])

            # Edge attributes: [relation_type, weight]
            rel_type = data.get('relation_type', 0)
            weight = data.get('weight', 1.0)
            edge_attr.append([rel_type, weight])

        if edge_index:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
