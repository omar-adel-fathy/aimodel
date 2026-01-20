from src.scene.base import BaseSceneGraph
import networkx as nx
import torch
from torch_geometric.data import Data
from typing import Dict, Any, List

class SceneGraph(BaseSceneGraph):
    """
    Concrete implementation of the Scene Graph using NetworkX.
    Manages objects and their relationships, and supports conversion to PyTorch Geometric data.
    """
    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object node with attributes.
        Expected attributes for full functionality:
        - position: [x, y, z]
        - velocity: [vx, vy, vz]
        - radius: r
        - mass: m
        - rotation: [w, x, y, z] (quaternion)
        - color: [r, g, b]
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a directed edge representing a relationship.
        """
        if attributes is None:
            attributes = {}
        attributes['relation_type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        """
        Converts the NetworkX graph to a PyTorch Geometric Data object.
        Nodes are converted to a feature matrix (x).
        Edges are converted to adjacency lists (edge_index) and attribute matrices (edge_attr).
        """
        node_ids = list(self.graph.nodes())
        if not node_ids:
            return Data()

        node_mapping = {node_id: i for i, node_id in enumerate(node_ids)}

        # Node features (15 dims)
        # 3 pos, 3 vel, 1 rad, 1 mass, 4 rot, 3 color
        node_features = []
        for node_id in node_ids:
            attrs = self.graph.nodes[node_id]
            pos = attrs.get('position', [0.0]*3)
            vel = attrs.get('velocity', [0.0]*3)
            rad = [attrs.get('radius', 1.0)]
            mass = [attrs.get('mass', 1.0)]
            rot = attrs.get('rotation', [1.0, 0.0, 0.0, 0.0]) # w, x, y, z
            col = attrs.get('color', [0.5]*3)

            # Ensure all are lists/floats and flat
            feature_vec = (
                list(pos) +
                list(vel) +
                list(rad) +
                list(mass) +
                list(rot) +
                list(col)
            )
            node_features.append(feature_vec)

        x = torch.tensor(node_features, dtype=torch.float)

        # Edge features
        edge_index = []
        edge_attrs = []

        # Simple mapping for relation types to integers
        # In a production system, this should be a managed Enum or Registry
        relation_map = {"collision": 1, "joint": 2, "visual": 0, "gravity": 3}

        for u, v, data in self.graph.edges(data=True):
            idx_u = node_mapping[u]
            idx_v = node_mapping[v]
            edge_index.append([idx_u, idx_v])

            r_type_str = data.get('relation_type', 'visual')
            r_type = relation_map.get(r_type_str, 0)
            weight = data.get('weight', 1.0)

            edge_attrs.append([float(r_type), float(weight)])

        if edge_index:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
