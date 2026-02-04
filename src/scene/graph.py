import networkx as nx
import torch
from torch_geometric.data import Data
from src.scene.base import BaseSceneGraph
from typing import Dict, Any, List

class SceneGraph(BaseSceneGraph):
    def __init__(self):
        super().__init__()
        self.relation_map = {
            'collision': 0,
            'attachment': 1,
            'proximity': 2
        }

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        # Ensure default attributes if missing
        default_attrs = {
            'position': [0.0, 0.0, 0.0],
            'velocity': [0.0, 0.0, 0.0],
            'radius': 1.0,
            'mass': 1.0,
            'orientation': [0.0, 0.0, 0.0, 1.0], # Quaternion
            'color': [1.0, 1.0, 1.0]
        }
        final_attrs = default_attrs.copy()
        final_attrs.update(attributes)
        self.graph.add_node(obj_id, **final_attrs)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        if attributes is None:
            attributes = {}

        if relation_type not in self.relation_map:
            raise ValueError(f"Unknown relation type: {relation_type}")

        edge_attrs = attributes.copy()
        edge_attrs['relation_type'] = self.relation_map[relation_type]
        edge_attrs['weight'] = edge_attrs.get('weight', 1.0)

        self.graph.add_edge(source_id, target_id, **edge_attrs)

    def to_torch_geometric(self) -> Data:
        if self.graph.number_of_nodes() == 0:
            return Data(x=torch.zeros(0, 15), edge_index=torch.zeros(2, 0, dtype=torch.long))

        # Map node IDs to indices
        node_ids = list(self.graph.nodes())
        node_to_idx = {node_id: i for i, node_id in enumerate(node_ids)}

        # Build node features
        features = []
        for node_id in node_ids:
            attrs = self.graph.nodes[node_id]
            f = []
            f.extend(attrs['position']) # 3
            f.extend(attrs['velocity']) # 3
            f.append(attrs['radius'])   # 1
            f.append(attrs['mass'])     # 1
            f.extend(attrs['orientation']) # 4
            f.extend(attrs['color'])    # 3
            features.append(f)

        x = torch.tensor(features, dtype=torch.float)

        # Build edges
        edge_indices = []
        edge_attrs = []
        for u, v, data in self.graph.edges(data=True):
            edge_indices.append([node_to_idx[u], node_to_idx[v]])
            # Edge attr: [relation_type, weight]
            edge_attrs.append([data['relation_type'], data['weight']])

        if len(edge_indices) > 0:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long)
            edge_attr = torch.zeros(0, 2, dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
