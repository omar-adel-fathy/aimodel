import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from src.world_model.base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    GNN-based world model using Mixture of Experts for dynamics prediction.
    """

    def __init__(self, input_dim=15, hidden_dim=64, output_dim=15, num_experts=4):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Encoder: Transform raw node features to hidden representation
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Graph Neural Network layer for structural information
        self.gnn = GCNConv(hidden_dim, hidden_dim)

        # Mixture of Experts for dynamics prediction (decoder)
        self.dynamics_decoder = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=output_dim
        )

    def step(self, state, action=None):
        """
        Advance the world state by one step.
        state: torch_geometric.data.Data object
        """
        x, edge_index, edge_attr = state.x, state.edge_index, state.edge_attr

        # Encode node features
        h = self.encoder(x)

        # Apply GNN layer
        # Using edge weight if available (assuming 2nd attr is weight based on Graph implementation)
        edge_weight = None
        if edge_attr is not None and edge_attr.shape[1] > 1:
            edge_weight = edge_attr[:, 1]

        h = self.gnn(h, edge_index, edge_weight=edge_weight)
        h = F.relu(h)

        # Predict state update (delta) using MoE
        delta = self.dynamics_decoder(h)

        # Update state (residual connection)
        # We assume the output corresponds to the input features and add them
        # In a real physics engine, we might only update position/velocity
        next_x = x + delta

        # Return a new state with updated features
        # Shallow copy to avoid modifying original in place if needed,
        # but PyG Data is mutable. We'll create a new object roughly.
        state.x = next_x
        return state

    def encode(self, observation):
        # In this simplified model, observation is already the graph state
        pass

    def decode(self, state):
        # In this simplified model, state is the representation
        pass
