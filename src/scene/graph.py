import networkx as nx
import torch
from torch_geometric.data import Data
from typing import Any, Dict, List
from .base import BaseSceneGraph

class SceneGraph(BaseSceneGraph):
    def __init__(self):
        super().__init__()

    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        Attributes expected: position, velocity, radius, mass, orientation, color
        """
        self.graph.add_node(obj_id, **attributes)

    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        if attributes is None:
            attributes = {}
        attributes['type'] = relation_type
        self.graph.add_edge(source_id, target_id, **attributes)

    def to_torch_geometric(self) -> Data:
        nodes = list(self.graph.nodes(data=True))
        if not nodes:
            return Data(x=torch.zeros(0, 15), edge_index=torch.zeros(2, 0, dtype=torch.long))

        node_map = {name: i for i, (name, _) in enumerate(nodes)}

        # Build node features
        # Layout: Pos [0:3], Vel [3:6], Rad [6], Mass [7], Orient [8:12], Color [12:15]
        x_list = []
        for _, data in nodes:
            # Default values if missing
            pos = list(data.get('position', [0.0, 0.0, 0.0]))
            vel = list(data.get('velocity', [0.0, 0.0, 0.0]))
            rad = [float(data.get('radius', 1.0))]
            mass = [float(data.get('mass', 1.0))]
            orient = list(data.get('orientation', [0.0, 0.0, 0.0, 1.0])) # Quaternion
            color = list(data.get('color', [0.5, 0.5, 0.5]))

            # Ensure lists are correct length just in case
            features = pos + vel + rad + mass + orient + color
            # Truncate or pad if necessary? Assuming correct inputs for now but ensuring float conversion
            x_list.append(features)

        x = torch.tensor(x_list, dtype=torch.float)

        # Build edges
        edge_index_list = []
        edge_attr_list = []
        for u, v, data in self.graph.edges(data=True):
            edge_index_list.append([node_map[u], node_map[v]])
            # Edge attr: [type_id, weight]
            # Map type string to int? For now use placeholder 1.0
            edge_attr_list.append([1.0, float(data.get('weight', 1.0))])

        if edge_index_list:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
