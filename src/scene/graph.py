import torch
import networkx as nx
from torch_geometric.data import Data
from src.scene.base import BaseSceneGraph
from typing import Any, Dict, List

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of the Scene Graph using NetworkX and PyTorch Geometric.
    """

    def __init__(self):
        super().__init__()
        self.node_feature_dim = 15
        # Relation type mapping: 'collision': 0, 'attachment': 1, 'proximity': 2
        self.relation_map = {'collision': 0, 'attachment': 1, 'proximity': 2}

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Expected attributes: 'pos', 'vel', 'radius', 'mass', 'orientation', 'color'.
        """
        # Set defaults if missing
        attrs = attributes.copy()
        if 'pos' not in attrs: attrs['pos'] = [0.0, 0.0, 0.0]
        if 'vel' not in attrs: attrs['vel'] = [0.0, 0.0, 0.0]
        if 'radius' not in attrs: attrs['radius'] = 1.0
        if 'mass' not in attrs: attrs['mass'] = 1.0
        if 'orientation' not in attrs: attrs['orientation'] = [0.0, 0.0, 0.0, 1.0] # Quaternion
        if 'color' not in attrs: attrs['color'] = [0.5, 0.5, 0.5] # Grey

        self.graph.add_node(obj_id, **attrs)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        if relation_type not in self.relation_map:
            raise ValueError(f"Unknown relation type: {relation_type}")

        attrs = attributes.copy() if attributes else {}
        attrs['relation_type'] = self.relation_map[relation_type]
        attrs['weight'] = attrs.get('weight', 1.0)

        self.graph.add_edge(source_id, target_id, **attrs)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric Data object.
        Node features: [pos(3), vel(3), radius(1), mass(1), orientation(4), color(3)]
        Edge attributes: [relation_type(1), weight(1)]
        """
        if self.graph.number_of_nodes() == 0:
            return Data(x=torch.zeros(0, self.node_feature_dim), edge_index=torch.zeros(2, 0, dtype=torch.long))

        # Create mapping from node_id to index
        node_ids = list(self.graph.nodes)
        node_to_idx = {node_id: i for i, node_id in enumerate(node_ids)}

        # Build node features
        x_list = []
        for node_id in node_ids:
            attrs = self.graph.nodes[node_id]
            # Flatten attributes into a single vector
            # Ensure lists are used even for scalars if needed, but usually users pass lists/floats
            pos = attrs['pos']
            vel = attrs['vel']
            rad = [attrs['radius']]
            mass = [attrs['mass']]
            ori = attrs['orientation']
            col = attrs['color']

            feature = pos + vel + rad + mass + ori + col
            x_list.append(feature)

        x = torch.tensor(x_list, dtype=torch.float)

        # Build edge index and attributes
        edge_index_list = []
        edge_attr_list = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = node_to_idx[u]
            dst_idx = node_to_idx[v]
            edge_index_list.append([src_idx, dst_idx])

            rel_type = [float(data['relation_type'])]
            weight = [float(data['weight'])]
            edge_attr_list.append(rel_type + weight)

        if edge_index_list:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
