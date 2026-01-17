import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, global_mean_pool
from torch_geometric.data import Data
from typing import Any, Optional

from .base import BaseWorldModel
from ..utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    GNN-based World Model using NNConv for physics interactions
    and Sparse MoE for dynamics prediction.
    """
    def __init__(self, node_in_dim: int, edge_in_dim: int, hidden_dim: int, num_experts: int = 4, k: int = 2):
        super().__init__()
        self.node_in_dim = node_in_dim
        self.edge_in_dim = edge_in_dim
        self.hidden_dim = hidden_dim

        # Encoder: Transform raw node features to hidden state
        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Edge Encoder: Transform raw edge features to be used by NNConv
        # NNConv requires a neural network that maps edge features to shape [out_channels * in_channels]
        # Here we map edge_in -> hidden * hidden
        self.edge_nn = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim * hidden_dim)
        )

        # GNN Layer: Interaction Network style using NNConv
        self.gnn_layer = NNConv(hidden_dim, hidden_dim, self.edge_nn, aggr='mean')

        # Dynamics Model: Predicts change in state (delta)
        # Using Mixture of Experts
        self.dynamics_moe = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=hidden_dim,
            k=k
        )

        # Decoder: Transform hidden state back to physical state (position, velocity, etc.)
        # We predict a delta for the node features
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_in_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        """
        Forward pass for one time step.
        """
        # 1. Encode
        h = self.node_encoder(x)

        # 2. Process Interactions (Message Passing)
        if edge_index.numel() > 0:
            h_interaction = self.gnn_layer(h, edge_index, edge_attr)
            h = h + h_interaction # Residual connection

        # 3. Predict Dynamics using MoE
        h_next = self.dynamics_moe(h)
        h = h + h_next # Residual connection

        # 4. Decode to Delta
        delta = self.decoder(h)

        return delta

    def step(self, state: Data, action: Optional[Any] = None) -> Data:
        """
        Advance the world state by one step.
        Input state is a PyTorch Geometric Data object.
        """
        x, edge_index, edge_attr = state.x, state.edge_index, state.edge_attr

        # Predict delta
        delta = self.forward(x, edge_index, edge_attr)

        # Update state (Euler integration for simplicity)
        # In a real physics engine, we would handle pos/vel integration more carefully.
        # Here we assume the model learns to predict the next state directly or the residual.
        # Let's assume residual learning: x_next = x + delta
        x_next = x + delta

        # Create new state
        next_state = Data(x=x_next, edge_index=edge_index, edge_attr=edge_attr)
        return next_state

    def encode(self, observation: Any) -> Any:
        # Already handled in forward/step implicitly or via SceneGraph conversion
        pass

    def decode(self, state: Any) -> Any:
        # Returns the raw node features
        return state.x
