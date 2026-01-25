import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from .base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    World Model powered by Graph Neural Networks and Mixture of Experts.
    Predicts the future state of the world graph.
    """
    def __init__(self, input_dim=15, hidden_dim=64, edge_dim=2, num_experts=4, k=1):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Encoder: Graph Convolutional Network
        # Using GCNConv for structural encoding
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics Decoder: MoE
        # Takes the encoded graph state and predicts the change (delta)
        self.dynamics = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=input_dim,
            k=k
        )

    def forward(self, x, edge_index, edge_attr=None):
        """
        Forward pass.
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Graph connectivity [2, num_edges]
            edge_attr: Edge features [num_edges, edge_dim]
        """
        # Extract edge weights if available (assuming index 1 is weight)
        edge_weight = None
        if edge_attr is not None and edge_attr.shape[1] >= 2:
            edge_weight = edge_attr[:, 1]

        # Encoding
        x_enc = self.conv1(x, edge_index, edge_weight=edge_weight)
        x_enc = F.relu(x_enc)
        x_enc = self.conv2(x_enc, edge_index, edge_weight=edge_weight)
        x_enc = F.relu(x_enc)

        # Dynamics prediction
        delta = self.dynamics(x_enc)

        return delta

    def step(self, state, action=None):
        """
        Advance the world state by one step.
        Args:
            state: torch_geometric.data.Data object
            action: Optional action (ignored for now)
        Returns:
            Updated state object
        """
        # Predict delta
        delta = self.forward(state.x, state.edge_index, getattr(state, 'edge_attr', None))

        # Update node features
        state.x = state.x + delta

        return state

    def encode(self, observation):
        """
        Encode raw observations into the internal world state.
        For this model, we assume observation is already a graph or compatible format.
        """
        return observation

    def decode(self, state):
        """
        Decode the state into an observable representation.
        """
        return state
