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
    World Model powered by Graph Neural Networks (GNN) and Mixture of Experts (MoE).
    Simulates physics dynamics and encodes structure.
    """
    def __init__(self, input_dim: int = 15, hidden_dim: int = 128, edge_dim: int = 2, num_experts: int = 4, k: int = 2):
        super().__init__()

        # Encoder: Graph Convolution
        # We process the graph structure to get latent node embeddings
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics: Mixture of Experts
        # Predicts the delta (change in state) based on current state and structure
        # Input to MoE is the node embedding
        self.dynamics = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=input_dim, # Predicting delta of the full state
            k=k,
            hidden_dim=hidden_dim
        )

        # Optional: Edge processing can be added here

    def encode(self, data: Data) -> torch.Tensor:
        """
        Encode graph data into latent representations.
        """
        x, edge_index = data.x, data.edge_index

        # First layer
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        # Second layer
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        return x

    def decode(self, state: torch.Tensor) -> torch.Tensor:
        """
        In this architecture, decoding usually happens via the Renderer.
        This method might just return the state or a projection of it.
        """
        return state

    def step(self, state: Data, action: Optional[Any] = None) -> Data:
        """
        Predict the next state of the world (physics simulation step).
        """
        # 1. Encode structure and features
        latent = self.encode(state)

        # 2. Predict dynamics (delta) using MoE
        # MoE takes latent node embeddings and predicts change in original feature space
        delta = self.dynamics(latent)

        # 3. Apply residual update
        next_x = state.x + delta

        # 4. Return new state (construct new Data object)
        # We assume topology (edge_index) doesn't change in a single step for this simple physics
        next_state = Data(x=next_x, edge_index=state.edge_index, edge_attr=state.edge_attr)

        return next_state
