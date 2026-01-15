import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from typing import Any, Optional
from src.world_model.base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    World Model using GNN for physics encoding and MoE for dynamics.
    """
    def __init__(self, input_dim: int = 15, hidden_dim: int = 64, output_dim: int = 15, num_experts: int = 4, top_k: int = 2):
        # Initialize nn.Module first
        nn.Module.__init__(self)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Encoder: GNN to process the graph structure
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics Processor (Decoder): Mixture of Experts
        # It takes the latent state of nodes and predicts the next state (or delta).
        self.moe = MixtureOfExperts(num_experts, hidden_dim, output_dim, top_k=top_k)

        self.relu = nn.ReLU()

    def encode(self, observation: Data) -> torch.Tensor:
        """
        Encode graph observation to latent node embeddings.
        """
        x, edge_index = observation.x, observation.edge_index

        x = self.conv1(x, edge_index)
        x = self.relu(x)
        x = self.conv2(x, edge_index)
        x = self.relu(x)

        return x

    def decode(self, state: torch.Tensor) -> torch.Tensor:
        """
        Predict next state (delta) from latent embeddings using MoE.
        """
        # state is (num_nodes, hidden_dim)
        delta = self.moe(state)
        return delta

    def step(self, state: Data, action: Optional[Any] = None) -> Data:
        """
        Advance the world state by one step.
        """
        # Encode
        latent = self.encode(state)

        # Decode (Predict delta)
        delta = self.decode(latent)

        # Apply delta to current state
        next_x = state.x + delta

        # Return new state with same structure
        next_state = Data(x=next_x, edge_index=state.edge_index)

        return next_state

    def forward(self, data: Data):
        """
        Forward pass mainly used for training.
        Returns the predicted next state features (not the full Data object).
        """
        latent = self.encode(data)
        delta = self.decode(latent)
        return data.x + delta
