import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from typing import Any, Optional

from .base import BaseWorldModel
from ..utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    GNN-based World Model using PyTorch Geometric and Mixture of Experts.
    """
    def __init__(self, input_dim: int = 15, hidden_dim: int = 64, num_experts: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Encoder: Projects input features to hidden space
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )

        # GNN Layer for structural message passing
        # Using GCNConv for simplicity, could be replaced with more complex layers (e.g. InteractionNetwork)
        self.gnn = GCNConv(hidden_dim, hidden_dim)

        # Dynamics Decoder using Mixture of Experts
        # Predicts the delta (change) in the state
        self.dynamics_moe = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=input_dim # Predicting delta in original feature space
        )

    def encode(self, observation: Data) -> torch.Tensor:
        """
        Encode graph data into latent representation.
        """
        x, edge_index = observation.x, observation.edge_index
        h = self.encoder(x)
        h = self.gnn(h, edge_index)
        h = F.relu(h)
        return h

    def decode(self, state: torch.Tensor) -> torch.Tensor:
        """
        Predict the change (delta) from the latent state.
        """
        delta = self.dynamics_moe(state)
        return delta

    def step(self, state: Data, action: Optional[Any] = None) -> Data:
        """
        Advance the world state by one step.
        state: torch_geometric.data.Data object
        """
        # 1. Encode structure and current state
        latent = self.encode(state)

        # 2. Predict dynamics (delta)
        delta = self.decode(latent)

        # 3. Apply physics integration (residual connection)
        # new_state = old_state + delta
        # We need to be careful about what we update.
        # Position (0-3) updates by Velocity * dt (handled implicitly if model learns it)
        # or we just let the model predict the next state directly.
        # The prompt says "residual connection strategy... delta is added".

        next_x = state.x + delta

        # Return new state with same structure but updated features
        next_state = state.clone()
        next_state.x = next_x

        return next_state
