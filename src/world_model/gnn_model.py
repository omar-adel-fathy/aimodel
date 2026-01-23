from .base import BaseWorldModel
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    def __init__(self, input_dim=15, hidden_dim=64, output_dim=15, num_experts=4):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Encoder: GNN to capture structure
        # GCNConv expects edge_index
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics: MoE to predict change
        self.moe = MixtureOfExperts(num_experts, hidden_dim, hidden_dim, k=2)

        # Decoder: Project back to state space (predicting delta)
        self.decoder = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        # x: [num_nodes, input_dim]
        # edge_index: [2, num_edges]

        h = self.conv1(x, edge_index)
        h = torch.relu(h)
        h = self.conv2(h, edge_index)
        h = torch.relu(h)

        # Apply MoE
        h_moe = self.moe(h)

        # Predict delta
        delta = self.decoder(h_moe)

        return delta

    def step(self, state, action=None):
        """
        state: torch_geometric.data.Data object
        """
        x, edge_index = state.x, state.edge_index

        # Predict delta
        delta = self.forward(x, edge_index)

        # Update state
        next_x = x + delta

        # Construct next state object
        next_state = state.clone()
        next_state.x = next_x

        return next_state

    def encode(self, observation):
        return observation

    def decode(self, state):
        return state
