import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from .base import BaseWorldModel
from ..utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    GNN-based World Model using Message Passing and MoE for dynamics.
    """
    def __init__(self, input_dim=15, hidden_dim=64, num_experts=4):
        super().__init__()
        # Encoder (GNN)
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics (MoE)
        # Predict delta of state. Output dim same as input dim.
        self.moe = MixtureOfExperts(num_experts, hidden_dim, input_dim, k=2)

    def step(self, state, action=None):
        """
        Predict next state.
        state: torch_geometric.data.Data
        """
        x, edge_index, edge_attr = state.x, state.edge_index, state.edge_attr

        if x.size(0) == 0:
            return x

        # 1. Encode structure
        # GCNConv expects edge_weight to be 1D. edge_attr is [type, weight].
        # We use the weight component (index 1) if available.
        edge_weight = None
        if edge_attr is not None and edge_attr.size(0) > 0 and edge_attr.size(1) > 1:
             edge_weight = edge_attr[:, 1]

        h = self.conv1(x, edge_index, edge_weight)
        h = F.relu(h)
        h = self.conv2(h, edge_index, edge_weight)
        h = F.relu(h)

        # 2. Predict dynamics (delta)
        delta = self.moe(h)

        # 3. Apply physics (Integration)
        # We add the predicted delta to the current state.
        # This residual connection helps learn updates (like velocity changes).
        next_x = x + delta
        return next_x

    def encode(self, observation):
        # In this simple model, observation is already the graph state
        return observation

    def decode(self, state):
        return state
