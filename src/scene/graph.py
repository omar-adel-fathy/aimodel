import networkx as nx
import torch
from torch_geometric.data import Data
from src.scene.base import BaseSceneGraph
from typing import Dict, Any, List

class SceneGraph(BaseSceneGraph):
    def __init__(self):
        super().__init__()
        # Relation types mapping: collision(0), attachment(1), proximity(2)
        self.relation_map = {'collision': 0, 'attachment': 1, 'proximity': 2}

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Attributes expected keys for full features: 'position', 'velocity', 'radius', 'mass', 'orientation', 'color'
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = self.relation_map.get(relation_type, -1)
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object.
        Node features (x): [Pos(3), Vel(3), Radius(1), Mass(1), Orient(4), Color(3)] -> 15 dims
        Edge features (edge_attr): [RelationType(1), Weight(1)] -> 2 dims
        """
        nodes = list(self.graph.nodes(data=True))
        if not nodes:
             return Data(x=torch.empty((0, 15)), edge_index=torch.empty((2, 0), dtype=torch.long), edge_attr=torch.empty((0, 2)))

        # Create mapping from node_id to index
        node_to_idx = {node_id: i for i, (node_id, _) in enumerate(nodes)}

        features = []
        for _, data in nodes:
            pos = data.get('position', [0.0]*3)
            vel = data.get('velocity', [0.0]*3)
            rad = [data.get('radius', 1.0)]
            mass = [data.get('mass', 1.0)]
            orient = data.get('orientation', [0.0, 0.0, 0.0, 1.0]) # Quaternion
            color = data.get('color', [1.0, 1.0, 1.0]) # RGB

            # Ensure lists
            if not isinstance(pos, list): pos = list(pos)
            if not isinstance(vel, list): vel = list(vel)
            if not isinstance(orient, list): orient = list(orient)
            if not isinstance(color, list): color = list(color)

            feat = pos + vel + rad + mass + orient + color
            # Pad if short (though we expect correct inputs)
            while len(feat) < 15:
                feat.append(0.0)

            features.append(feat)

        x = torch.tensor(features, dtype=torch.float)

        edge_indices = []
        edge_attrs = []

        for u, v, data in self.graph.edges(data=True):
            if u not in node_to_idx or v not in node_to_idx:
                continue
            u_idx = node_to_idx[u]
            v_idx = node_to_idx[v]
            edge_indices.append([u_idx, v_idx])

            # Edge attr: relation_type, weight (default 1.0)
            rel_type = data.get('relation_type', 0)
            weight = data.get('weight', 1.0)
            edge_attrs.append([rel_type, weight])

        if edge_indices:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
