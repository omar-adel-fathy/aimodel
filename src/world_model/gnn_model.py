from typing import Any, Optional
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from src.world_model.base import BaseWorldModel
from src.utils.moe import SparseMoE

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    GNN-based World Model with Sparse MoE Dynamics.
    """
    def __init__(self, input_dim: int = 15, hidden_dim: int = 64, num_experts: int = 4, k: int = 2):
        super().__init__()

        # Encoder: Simple GCN for now (Spatial)
        self.encoder = GCNConv(input_dim, hidden_dim)

        # Dynamics: MoE (Temporal/Physics)
        # In a real GN simulator, this would be an InteractionNetwork or similar.
        # Here we use the MoE to predict the delta/next state features.
        self.dynamics = SparseMoE(num_experts, hidden_dim, hidden_dim, k=k)

        # Decoder: Project back to state space
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def encode(self, observation: Any) -> Any:
        """
        Encode graph observation.
        observation: PyG Data object
        """
        x, edge_index = observation.x, observation.edge_index
        # Apply GNN
        encoded = self.encoder(x, edge_index)
        encoded = torch.relu(encoded)
        return encoded

    def step(self, state: Any, action: Optional[Any] = None) -> Any:
        """
        Predict next state embedding.
        state: Encoded state (tensor)
        """
        # Apply MoE Dynamics
        # This models the transition: z_t+1 = z_t + MoE(z_t)
        delta = self.dynamics(state)
        next_state = state + delta
        return next_state

    def decode(self, state: Any) -> Any:
        """
        Decode back to physical state (x, v, etc.)
        """
        return self.decoder(state)

    def forward(self, data):
        """
        End-to-end forward pass for training.
        Returns predicted next physical state.
        """
        z = self.encode(data)
        z_next = self.step(z)
        state_next = self.decode(z_next)
        return state_next
