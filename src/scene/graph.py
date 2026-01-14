from typing import Any, Dict, List, Optional
import networkx as nx
import torch
from torch_geometric.data import Data
from src.scene.base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of the Scene Graph.
    Manages objects and relations, converts to PyG Data.
    """
    def __init__(self):
        super().__init__()
        # We can enforce node attribute schema here if needed
        # Expected attributes: pos (3), vel (3), radius (1), mass (1), orientation (4), rgb (3) -> total 15

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object node to the graph.
        attributes should contain tensors or lists that can be converted to tensors.
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a directed edge.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert to PyTorch Geometric Data object.
        We assume nodes have a 'feature' attribute or we construct it from specific fields.
        For this implementation, let's assume attributes are stored individually and we concat them.
        """
        if self.graph.number_of_nodes() == 0:
            return Data()

        # Create mapping from node_id to index
        node_ids = list(self.graph.nodes())
        node_mapping = {node_id: i for i, node_id in enumerate(node_ids)}

        # Construct Node Features (x)
        # We expect specific keys for physics: pos, vel, radius, mass, orientation, rgb
        # If they are missing, we fill with zeros.

        feature_list = []
        for node_id in node_ids:
            attrs = self.graph.nodes[node_id]

            # Helper to get tensor
            def get_tensor(key, shape):
                val = attrs.get(key, torch.zeros(shape))
                if not isinstance(val, torch.Tensor):
                    val = torch.tensor(val, dtype=torch.float)
                return val

            pos = get_tensor('pos', (3,))
            vel = get_tensor('vel', (3,))
            radius = get_tensor('radius', (1,))
            mass = get_tensor('mass', (1,))
            orientation = get_tensor('orientation', (4,))
            rgb = get_tensor('rgb', (3,))

            # Concatenate: 3+3+1+1+4+3 = 15 dims
            node_feat = torch.cat([pos, vel, radius, mass, orientation, rgb])
            feature_list.append(node_feat)

        x = torch.stack(feature_list)

        # Construct Edges (edge_index)
        edge_indices = []
        edge_attrs = []

        for u, v, data in self.graph.edges(data=True):
            src_idx = node_mapping[u]
            dst_idx = node_mapping[v]
            edge_indices.append([src_idx, dst_idx])

            # Handle edge attributes if needed. For now, maybe just relation type encoding?
            # Let's assume a simple dummy attribute for now.
            edge_attrs.append(1.0) # Placeholder

        if edge_indices:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float).unsqueeze(1)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 1), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
