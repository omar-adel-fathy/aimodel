import networkx as nx
import torch
from torch_geometric.data import Data
import numpy as np

class SceneGraph:
    """
    Manages the scene graph using NetworkX and handles conversion to PyTorch Geometric Data.
    """
    def __init__(self):
        self.graph = nx.DiGraph()
        self.next_id = 0

    def add_object(self, pos, vel, radius, mass, orientation, color, label=None):
        """
        Adds an object to the scene.

        Args:
            pos: (3,) array-like
            vel: (3,) array-like
            radius: scalar
            mass: scalar
            orientation: (4,) array-like (quaternion)
            color: (3,) array-like (RGB)
            label: Optional string label

        Returns:
            int: The node ID of the added object
        """
        node_id = self.next_id
        self.next_id += 1

        # Ensure everything is tensor-compatible
        # 3 pos + 3 vel + 1 radius + 1 mass + 4 ori + 3 color = 15 dims
        features = np.concatenate([
            np.array(pos).flatten(),
            np.array(vel).flatten(),
            np.array([radius]),
            np.array([mass]),
            np.array(orientation).flatten(),
            np.array(color).flatten()
        ])

        if features.shape[0] != 15:
            raise ValueError(f"Expected 15 features, got {features.shape[0]}")

        self.graph.add_node(node_id, x=features, label=label if label else str(node_id))
        return node_id

    def add_relation(self, source, target, relation_type, weight=1.0):
        """
        Adds a directed edge between objects.

        Args:
            source: source node ID
            target: target node ID
            relation_type: integer or embedding representing relation type
            weight: scalar weight
        """
        self.graph.add_edge(source, target, edge_attr=[relation_type, weight])

    def to_geometric_data(self):
        """
        Converts the NetworkX graph to a PyTorch Geometric Data object.

        Returns:
            torch_geometric.data.Data
        """
        if self.graph.number_of_nodes() == 0:
            return Data()

        # Extract node features
        # Iterate in order of node indices to ensure consistency
        nodes = sorted(self.graph.nodes(data=True))
        x_list = [node_data['x'] for _, node_data in nodes]
        x = torch.tensor(np.array(x_list), dtype=torch.float)

        # Extract edge index and attributes
        if self.graph.number_of_edges() > 0:
            edges = list(self.graph.edges(data=True))
            edge_index = torch.tensor([[e[0], e[1]] for e in edges], dtype=torch.long).t().contiguous()

            # Assuming edge_attr is simpler for now, just weight or type
            # Here we take the list we stored: [relation_type, weight]
            edge_attr_list = [e[2]['edge_attr'] for e in edges]
            edge_attr = torch.tensor(np.array(edge_attr_list), dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
