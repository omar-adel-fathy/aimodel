import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from .base import BaseWorldModel
from ..utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    def __init__(self, input_dim=15, hidden_dim=64, num_experts=4, k=1):
        # Initialize both parent classes
        BaseWorldModel.__init__(self)
        nn.Module.__init__(self)

        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        self.dynamics_model = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=input_dim, # Predicting delta for all features
            k=k
        )

    def encode(self, observation):
        """
        Converts the observation (SceneGraph) to PyG Data.
        """
        if hasattr(observation, 'to_torch_geometric'):
            return observation.to_torch_geometric()
        return observation

    def forward(self, x, edge_index, edge_weight=None):
        """
        Forward pass of the neural network.
        """
        h = self.conv1(x, edge_index, edge_weight)
        h = F.relu(h)
        h = self.conv2(h, edge_index, edge_weight)
        h = F.relu(h)

        delta = self.dynamics_model(h)
        return delta

    def step(self, state, action=None):
        """
        Advance the world state by one step.
        state: A SceneGraph instance.
        """
        # Convert to PyG Data
        data = self.encode(state)

        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # Use edge weight if available (2nd dim of edge_attr)
        edge_weight = None
        if edge_attr is not None and edge_attr.size(1) > 1:
            edge_weight = edge_attr[:, 1]

        # Run model
        # Ensure model is on same device as data
        device = next(self.parameters()).device
        x = x.to(device)
        edge_index = edge_index.to(device)
        if edge_weight is not None:
            edge_weight = edge_weight.to(device)

        delta = self.forward(x, edge_index, edge_weight)

        # Update State (Residual connection)
        new_x = x + delta

        # Update the SceneGraph object with new values
        # We assume the order of nodes in graph.nodes() is stable and matches to_torch_geometric
        # (which is true for standard python dicts/networkx usually, but guaranteed if we iterate same way)

        nodes = list(state.graph.nodes(data=True))
        new_x_cpu = new_x.detach().cpu()

        for i, (node_id, attrs) in enumerate(nodes):
            features = new_x_cpu[i].numpy()

            # Update attributes
            # Layout: Pos [0:3], Vel [3:6], Rad [6], Mass [7], Orient [8:12], Color [12:15]
            state.graph.nodes[node_id]['position'] = features[0:3].tolist()
            state.graph.nodes[node_id]['velocity'] = features[3:6].tolist()
            state.graph.nodes[node_id]['radius'] = float(features[6])
            state.graph.nodes[node_id]['mass'] = float(features[7])
            state.graph.nodes[node_id]['orientation'] = features[8:12].tolist()
            state.graph.nodes[node_id]['color'] = features[12:15].tolist()

        return state

    def decode(self, state):
        return state
