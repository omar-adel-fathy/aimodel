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
    GNN-based World Model with Mixture of Experts for dynamics prediction.
    """
    def __init__(self, input_dim: int = 15, hidden_dim: int = 64, num_experts: int = 4, k: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Encoder
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # Processor (GNN)
        # Using GCNConv as per memory instructions
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Decoder (Dynamics with MoE)
        # Predicts the delta of the state (residual)
        self.dynamics_moe = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=input_dim,
            k=k
        )

    def encode(self, observation: Data) -> torch.Tensor:
        """
        Encode the graph observation.
        """
        x, edge_index, edge_attr = observation.x, observation.edge_index, observation.edge_attr

        # Initial encoding
        h = F.relu(self.encoder(x))

        # Extract edge weights (2nd dimension of edge_attr)
        edge_weight = None
        if edge_attr is not None and edge_attr.size(1) > 1:
            edge_weight = edge_attr[:, 1]

        # Message Passing
        h = self.conv1(h, edge_index, edge_weight=edge_weight)
        h = F.relu(h)
        h = self.conv2(h, edge_index, edge_weight=edge_weight)
        h = F.relu(h)

        return h

    def decode(self, state: torch.Tensor) -> torch.Tensor:
        """
        Decode the latent state to state delta.
        """
        return self.dynamics_moe(state)

    def step(self, state: Data, action: Optional[Any] = None) -> Data:
        """
        Advance the world state by one step.
        """
        # Encode graph structure and current state to get latent representation
        h = self.encode(state)

        # Predict delta using MoE
        delta = self.decode(h)

        # Update state (Residual connection)
        # We clamp or normalize if necessary, but for now simple addition
        new_x = state.x + delta

        # Update the Data object.
        # Note: In a real simulation, we might update position based on velocity * dt, etc.
        # But for a learnable physics engine, the model learns to output the full delta.
        # Ideally, we should enforce physical constraints (e.g. pos += vel * dt),
        # but the prompt says "Graph Networks as Learnable Physics Engines", which usually learn the integrator or the derivatives.
        # Assuming the model learns the delta for all features.

        new_state = state.clone()
        new_state.x = new_x

        return new_state
