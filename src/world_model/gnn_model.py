import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from src.world_model.base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(nn.Module, BaseWorldModel):
    """
    GNN-based World Model with Mixture of Experts for dynamics.
    """
    def __init__(self, input_dim=15, hidden_dim=64, output_dim=15, num_experts=4, k=2):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # MoE for dynamics prediction
        self.moe = MixtureOfExperts(num_experts, hidden_dim, output_dim, k=k)

    def step(self, state, action=None):
        """
        Advance the world state by one step.
        """
        # state is a PyTorch Geometric Data object
        x, edge_index, edge_attr = state.x, state.edge_index, state.edge_attr

        # Handle edge weights if available
        edge_weight = None
        if edge_attr is not None and edge_attr.numel() > 0:
             if edge_attr.dim() > 1 and edge_attr.size(1) > 1:
                 edge_weight = edge_attr[:, 1]
             elif edge_attr.dim() == 1:
                 edge_weight = edge_attr

        # Encoder (GNN)
        h = self.conv1(x, edge_index, edge_weight)
        h = torch.relu(h)
        h = self.conv2(h, edge_index, edge_weight)
        h = torch.relu(h)

        # Dynamics (MoE)
        delta = self.moe(h)

        # Update state (Residual connection)
        # We update the node features directly.
        next_x = x + delta

        # Update the state object in place (or copy if needed)
        # For this implementation, updating in place is fine as 'step' implies transition.
        # But to be safe and functional, we should ideally clone.
        # However, Data objects are mutable.
        state.x = next_x
        return state

    def encode(self, observation):
        return observation

    def decode(self, state):
        return state
