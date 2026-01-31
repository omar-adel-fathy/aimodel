import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from src.world_model.base import BaseWorldModel
from src.utils.moe import MixtureOfExperts
from torch_geometric.data import Data
from typing import Any, Optional

class GNNWorldModel(nn.Module, BaseWorldModel):
    """
    World Model powered by Graph Neural Networks and Mixture of Experts.
    Predicts the future state of the world based on object interactions.
    """
    def __init__(self, input_dim=15, hidden_dim=64, edge_dim=2, num_experts=4, k=1):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Encoder: GNN to process structure
        # Using GCNConv for simplicity.
        # Note: GCNConv does not naturally handle edge attributes beyond weight.
        # For full edge attribute support, GAT or custom MessagePassing is better.
        # But GCN is fine for this "plug-in" demonstration.
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics: MoE to predict state update (delta)
        # Input to MoE is the hidden state from GNN
        self.dynamics = MixtureOfExperts(
            num_experts=num_experts,
            input_dim=hidden_dim,
            output_dim=input_dim,
            k=k
        )

    def encode(self, data: Data) -> torch.Tensor:
        """
        Encode graph structure into node embeddings.
        """
        x, edge_index = data.x, data.edge_index

        edge_weight = None
        if data.edge_attr is not None and data.edge_attr.size(0) > 0:
             # Assuming second column is weight
             if data.edge_attr.size(1) >= 2:
                 edge_weight = data.edge_attr[:, 1]

        h = self.conv1(x, edge_index, edge_weight)
        h = torch.relu(h)
        h = self.conv2(h, edge_index, edge_weight)
        h = torch.relu(h)
        return h

    def step(self, state: Data, action: Optional[Any] = None) -> Data:
        """
        Predict the next state.
        """
        # Encode current state
        h = self.encode(state)

        # Predict delta using MoE
        delta = self.dynamics(h)

        # Update state (Residual connection)
        new_x = state.x + delta

        # Create new Data object
        new_state = state.clone()
        new_state.x = new_x

        return new_state

    def decode(self, state: Any) -> Any:
        """
        Decode the state into an observable representation.
        For now, just return the features.
        """
        return state.x
