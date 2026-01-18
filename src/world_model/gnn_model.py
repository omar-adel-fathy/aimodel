from typing import Any, Optional
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, NNConv
from .base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    GNN-based World Model with Mixture-of-Experts dynamics.
    """

    def __init__(self, input_dim: int = 15, hidden_dim: int = 64, output_dim: int = 15):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Encoder: Graph Neural Network
        # Using NNConv to incorporate edge attributes (relation type/weight) if needed,
        # but starting with simple GCN for structural encoding.
        # Actually, let's use a simple MLP encoder for nodes first, then GNN.
        self.node_encoder = nn.Linear(input_dim, hidden_dim)

        # GNN Layers
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics: Mixture of Experts
        # Predicts the residual change in state
        self.dynamics_moe = MixtureOfExperts(hidden_dim, hidden_dim, output_dim, num_experts=4, k=2)

    def step(self, state: Any, action: Optional[Any] = None) -> Any:
        """
        Advance the world state by one step.

        Args:
            state: torch_geometric.data.Data object
            action: Ignored for now

        Returns:
            next_state: torch_geometric.data.Data object with updated 'x'
        """
        x, edge_index, edge_attr = state.x, state.edge_index, state.edge_attr

        # 1. Encode
        h = self.encode(state)

        # 2. Dynamics (Predict residual)
        # We can also use global features here if we had them.
        delta_x = self.dynamics_moe(h)

        # 3. Update state (Euler integration style)
        next_x = x + delta_x

        # Create new Data object
        next_state = Data(x=next_x, edge_index=edge_index, edge_attr=edge_attr)
        if hasattr(state, 'pos'):
             # Update position if it's part of the features (indices 0-2)
             # Assuming delta_x updates position too.
             next_state.pos = next_x[:, 0:3]

        return next_state

    def encode(self, state: Any) -> torch.Tensor:
        """
        Encode graph state into latent node representations.
        """
        x, edge_index = state.x, state.edge_index

        # Encode node features
        x = torch.relu(self.node_encoder(x))

        # Message passing
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))

        return x

    def decode(self, state: Any) -> Any:
        """
        Pass-through for now, as the state is already the observable representation.
        """
        return state
