import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from typing import Any, Optional, Tuple

from .base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    World Model powered by a Graph Neural Network (GNN) and Mixture of Experts (MoE).
    Simulates physics and dynamics of the scene graph.
    """

    def __init__(self, node_dim: int = 15, hidden_dim: int = 64, num_experts: int = 4, k: int = 2):
        super().__init__()

        # Encoder: Project raw features to hidden state
        self.encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # GNN Layers for structural message passing
        # We use GCNConv. Note: GCNConv expects edge_index.
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics Decoder: MoE to predict next state delta
        # Input: hidden_dim (context from GNN)
        # Output: node_dim (delta for pos, vel, etc.)
        self.dynamics_moe = MixtureOfExperts(num_experts, hidden_dim, node_dim, k=k)

        self.node_dim = node_dim

    def encode(self, observation: Data) -> torch.Tensor:
        """
        Encode the graph observation into latent node embeddings.
        """
        x, edge_index = observation.x, observation.edge_index

        # Initial feature embedding
        h = self.encoder(x)

        # Message passing
        h = self.conv1(h, edge_index)
        h = F.relu(h)
        h = self.conv2(h, edge_index)
        h = F.relu(h)

        return h

    def decode(self, state: torch.Tensor) -> torch.Tensor:
        """
        Decode the latent state (or here, predict dynamics from latent state).
        Returns the predicted delta.
        """
        delta = self.dynamics_moe(state)
        return delta

    def step(self, state: Data, action: Optional[Any] = None) -> Data:
        """
        Advance the world state by one step.
        state: A torch_geometric.data.Data object representing the current scene.
        """
        # 1. Encode graph structure and features to get latent representation
        latent = self.encode(state)

        # 2. Predict dynamics (delta) using MoE
        delta = self.decode(latent)

        # 3. Update state
        # state.x contains [pos, vel, radius, mass, rot, color]
        # We assume the model learns to predict the change in all these.
        # In a strict physics engine, we might only predict forces/accel,
        # but here we allow learning general dynamics.

        new_x = state.x + delta

        # Return a new Data object with updated features
        # Structure (edge_index, edge_attr) remains same for this step
        # (unless we add logic for dynamic topology, which is out of scope for this basic step)
        new_state = Data(x=new_x, edge_index=state.edge_index, edge_attr=state.edge_attr)

        return new_state
