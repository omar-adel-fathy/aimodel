import networkx as nx
import torch
from torch_geometric.data import Data
from typing import Dict, Any, Optional
from src.scene.base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    def __init__(self):
        super().__init__()
        # self.graph is initialized in super as nx.DiGraph()

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        attributes should ideally contain: 'pos', 'vel', 'radius', 'mass', 'rotation', 'color'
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
        """
        # We need to map node IDs to indices to create edge_index
        nodes = list(self.graph.nodes(data=True))
        node_to_idx = {node_id: i for i, (node_id, _) in enumerate(nodes)}

        # Extract features
        x_list = []
        for _, data in nodes:
            # Construct feature vector [pos(3), vel(3), radius(1), mass(1), rotation(4), color(3)]
            # Total dims = 15
            pos = data.get('pos', [0.0, 0.0, 0.0])
            vel = data.get('vel', [0.0, 0.0, 0.0])
            radius = [data.get('radius', 1.0)]
            mass = [data.get('mass', 1.0)]
            rotation = data.get('rotation', [0.0, 0.0, 0.0, 1.0]) # Quaternion x,y,z,w
            color = data.get('color', [0.5, 0.5, 0.5])

            # Ensure all are lists/floats
            feature = list(pos) + list(vel) + radius + mass + list(rotation) + list(color)
            x_list.append(feature)

        x = torch.tensor(x_list, dtype=torch.float)

        # Extract edges
        edge_index_list = []
        edge_attr_list = []

        for u, v, data in self.graph.edges(data=True):
            if u in node_to_idx and v in node_to_idx:
                src_idx = node_to_idx[u]
                dst_idx = node_to_idx[v]
                edge_index_list.append([src_idx, dst_idx])

                # Simple encoding for relation type:
                # For now, we rely on numeric values if present, else 1.0
                # Ideally relation_type should be encoded.
                # Let's assign an arbitrary ID to strings for this demo.
                rel_type_str = data.get('relation_type', 'default')
                rel_type_id = float(hash(rel_type_str) % 100) / 100.0 # simple hashing for demo

                weight = data.get('weight', 1.0)
                edge_attr_list.append([rel_type_id, weight])

        if edge_index_list:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        # Create Data object
        # pos is usually needed for some geometric layers
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.pos = x[:, :3] # first 3 are position
        return data
