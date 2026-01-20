import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from typing import Any, Optional

from src.world_model.base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    World Model powered by Graph Neural Networks and Mixture of Experts.
    Encodes the scene graph structure and predicts object dynamics using sparse experts.
    """
    def __init__(self, input_dim: int = 15, hidden_dim: int = 64, output_dim: int = 15, num_experts: int = 4, k: int = 2):
        # Initialize parent classes
        BaseWorldModel.__init__(self)
        nn.Module.__init__(self)

        # Graph Encoder
        # Using GCNConv for structural encoding.
        # In a more advanced physics engine, this might be an InteractionNetwork.
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics Decoder (MoE)
        # Takes the node embeddings and predicts the change in state (delta).
        self.dynamics_moe = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=output_dim,
            k=k
        )

        self.activation = nn.ReLU()

    def step(self, state: Data, action: Optional[Any] = None) -> Data:
        """
        Predicts the next state of the world given the current state.

        Args:
            state: A torch_geometric.data.Data object containing x, edge_index, etc.
            action: Optional external forces or controls (not used in this simplified version).

        Returns:
            A new Data object representing the next state.
        """
        x, edge_index = state.x, state.edge_index

        # 1. Structural Encoding (Message Passing)
        # First hop
        h = self.conv1(x, edge_index)
        h = self.activation(h)

        # Second hop (captures 2-hop neighborhoods)
        h = self.conv2(h, edge_index)
        h = self.activation(h)

        # 2. Dynamics Prediction
        # Predict delta (change in state) using the MoE
        delta = self.dynamics_moe(h)

        # 3. State Update (Euler Integration / Residual)
        next_x = x + delta

        # Construct next state object
        # edge_index and edge_attr remain static in this simple model (no topology changes)
        next_state = Data(
            x=next_x,
            edge_index=edge_index,
            edge_attr=state.edge_attr if hasattr(state, 'edge_attr') else None
        )

        return next_state

    def encode(self, observation: Any) -> Any:
        """
        Passthrough for this architecture as we assume the observation
        is already processed into a Graph/Data object by the SceneGraph.
        """
        return observation

    def decode(self, state: Any) -> Any:
        """
        Returns the state features (e.g. for loss calculation).
        """
        return state.x
