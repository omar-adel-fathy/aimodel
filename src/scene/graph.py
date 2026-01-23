from .base import BaseSceneGraph
from typing import Any, Dict, List, Optional
import networkx as nx
import torch
from torch_geometric.data import Data

class SceneGraph(BaseSceneGraph):
    def __init__(self):
        super().__init__()

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        # Map node IDs to indices
        nodes = list(self.graph.nodes(data=True))
        node_indices = {node[0]: i for i, node in enumerate(nodes)}

        # Extract node features
        # Schema: pos (3), vel (3), radius(1), mass(1), orientation(4), color(3)
        # Total: 15 dimensions
        feature_vectors = []
        for _, data in nodes:
            vec = []
            vec.extend(data.get('pos', [0.0, 0.0, 0.0]))
            vec.extend(data.get('vel', [0.0, 0.0, 0.0]))
            vec.append(float(data.get('radius', 1.0)))
            vec.append(float(data.get('mass', 1.0)))
            vec.extend(data.get('orientation', [0.0, 0.0, 0.0, 1.0])) # quaternion
            vec.extend(data.get('color', [0.5, 0.5, 0.5])) # rgb
            feature_vectors.append(vec)

        if feature_vectors:
            x = torch.tensor(feature_vectors, dtype=torch.float)
        else:
            x = torch.empty((0, 15), dtype=torch.float)

        # Extract edges
        edge_indices = []
        edge_attrs = []

        for u, v, data in self.graph.edges(data=True):
            edge_indices.append([node_indices[u], node_indices[v]])
            # Edge attr: relation_type (mapped to int?) + weight
            # Placeholder: [type_hash, weight]
            # Ideally we'd map relation_type to an index.
            edge_attrs.append([1.0, data.get('weight', 1.0)])

        if edge_indices:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
