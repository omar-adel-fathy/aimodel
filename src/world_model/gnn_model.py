import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from src.world_model.base import BaseWorldModel
from src.utils.moe import MixtureOfExperts
from typing import Any, Optional

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    GNN-based World Model with Mixture of Experts dynamics.
    """
    def __init__(self, input_dim=15, hidden_dim=64, output_dim=15, num_experts=4, k=2):
        # Initialize both parent classes
        BaseWorldModel.__init__(self)
        nn.Module.__init__(self)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Encoder: Graph Convolutional Network
        # Using GCN for structural encoding
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics Decoder: Sparse Mixture of Experts
        # Predicts the change in state (delta) based on encoded structural features
        self.moe = MixtureOfExperts(num_experts, hidden_dim, output_dim, k=k)

    def forward(self, x, edge_index, edge_attr=None):
        """
        Forward pass of the neural network.
        Returns the predicted delta for the node features.
        """
        # Encode graph structure
        # Note: GCNConv can take edge_weight but we will ignore edge_attr for this simple GCN
        # unless we use a layer that supports multi-dim edge features.
        h = self.conv1(x, edge_index)
        h = torch.relu(h)
        h = self.conv2(h, edge_index)
        h = torch.relu(h)

        # Predict dynamics using MoE
        delta = self.moe(h)

        return delta

    def step(self, state: Any, action: Optional[Any] = None) -> Any:
        """
        Advance the world state by one step.
        state: torch_geometric.data.Data object
        """
        # Extract graph data
        x = state.x
        edge_index = state.edge_index
        edge_attr = getattr(state, 'edge_attr', None)

        # Run forward pass
        delta = self.forward(x, edge_index, edge_attr)

        # Update state (Euler integration style: next = current + delta)
        # In a more advanced physics engine, this would be:
        # pos += vel * dt
        # vel += acc * dt (where acc is predicted)
        # But here we let the model learn the full transition.
        x_next = x + delta

        # Update the state object in place (or strictly return a new one, but for Data objects inplace is easier)
        state.x = x_next

        # Ensure 'pos' attribute (used for geometry) is synchronized with the new features
        # Assuming first 3 features are position
        if hasattr(state, 'pos') and state.pos is not None:
             state.pos = x_next[:, :3]

        return state

    def encode(self, observation: Any) -> Any:
        """
        Encode raw observations into the internal world state.
        In this setup, we assume the observation is already a graph or converted to one.
        """
        return observation

    def decode(self, state: Any) -> Any:
        """
        Decode the state.
        """
        return state
