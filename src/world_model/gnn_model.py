import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from typing import Any, Optional
from .base import BaseWorldModel
from ..utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    World Model powered by GNNs for structure and MoE for dynamics.
    """
    def __init__(self, node_dim=15, edge_dim=2, hidden_dim=64, num_experts=4):
        super().__init__()
        self.node_dim = node_dim

        # Encoder: GNN layers
        # Note: GCNConv typically expects edge_weight as a separate tensor, not inside edge_attr
        self.conv1 = GCNConv(node_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics Predictor: MoE
        # Input: hidden state of node
        # Output: delta for position (3) + velocity (3) = 6
        self.dynamics_moe = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=6,
            k=min(2, num_experts)
        )

    def step(self, state: Any, action: Optional[Any] = None) -> Any:
        """
        Predict the next state of the world given the current graph state.
        state: torch_geometric.data.Data object
        """
        x, edge_index = state.x, state.edge_index
        edge_weight = None

        # Extract edge weight if available (2nd dim of edge_attr)
        if hasattr(state, 'edge_attr') and state.edge_attr is not None and state.edge_attr.size(1) > 1:
             edge_weight = state.edge_attr[:, 1]

        # 1. Encode structure
        # GCNConv signature: forward(x, edge_index, edge_weight=None)
        h = self.conv1(x, edge_index, edge_weight)
        h = F.relu(h)
        h = self.conv2(h, edge_index, edge_weight)
        h = F.relu(h)

        # 2. Predict dynamics (delta)
        delta = self.dynamics_moe(h)

        # 3. Integrate
        # Update Position (idxs 0-2) and Velocity (idxs 3-5)
        # We assume the model learns the residual dynamics.

        next_x = x.clone()

        # Apply updates
        next_x[:, 0:3] += delta[:, 0:3] # Update position
        next_x[:, 3:6] += delta[:, 3:6] # Update velocity

        # Return updated state (in place modification of a clone)
        # Ideally we should return a new Data object to avoid side effects if history is needed
        # But for 'step' it implies transition.

        state.x = next_x
        return state

    def encode(self, observation: Any) -> Any:
        return observation

    def decode(self, state: Any) -> Any:
        return state
