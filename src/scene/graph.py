import networkx as nx
import torch
from torch_geometric.data import Data
from typing import Dict, Any, List, Optional
from src.scene.base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of the Scene Graph.
    """
    def __init__(self):
        super().__init__()

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Attributes should ideally include: position, velocity, radius, mass, orientation, color.
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object.
        Constructs node features (x) and edge indices.
        """
        # We need a mapping from node_id to index
        nodes = list(self.graph.nodes(data=True))
        node_id_to_idx = {node_id: idx for idx, (node_id, _) in enumerate(nodes)}

        # Construct node features
        # Expected features: position(3), velocity(3), radius(1), mass(1), orientation(4), color(3) = 15 dims
        feature_list = []
        for _, data in nodes:
            # Helper to safely get tensor or default
            def get_tensor(key, default_val):
                val = data.get(key, default_val)
                if not isinstance(val, torch.Tensor):
                    # Check if it's a list or numpy array
                    val = torch.tensor(val, dtype=torch.float32)
                else:
                    val = val.float()
                return val

            pos = get_tensor('position', [0.0, 0.0, 0.0])
            vel = get_tensor('velocity', [0.0, 0.0, 0.0])
            rad = get_tensor('radius', [1.0]).view(-1) # Ensure 1D
            mass = get_tensor('mass', [1.0]).view(-1)
            orient = get_tensor('orientation', [1.0, 0.0, 0.0, 0.0]) # Quaternion w, x, y, z
            color = get_tensor('color', [0.5, 0.5, 0.5])

            # Concatenate
            features = torch.cat([pos, vel, rad, mass, orient, color], dim=0)
            feature_list.append(features)

        if feature_list:
            x = torch.stack(feature_list)
        else:
            x = torch.empty((0, 15), dtype=torch.float32)

        # Construct edge index
        edge_index = []

        for u, v, data in self.graph.edges(data=True):
            edge_index.append([node_id_to_idx[u], node_id_to_idx[v]])

        if edge_index:
            edge_index_tensor = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        else:
            edge_index_tensor = torch.empty((2, 0), dtype=torch.long)

        return Data(x=x, edge_index=edge_index_tensor)
