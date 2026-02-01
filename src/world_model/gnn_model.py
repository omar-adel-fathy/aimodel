import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from typing import Any, Optional
from .base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    World Model using GNN for physics simulation and MoE for dynamics prediction.
    """
    def __init__(self, input_dim: int = 15, hidden_dim: int = 64, output_dim: int = 6, num_experts: int = 4):
        super().__init__()

        # Encoder: Project raw node features to hidden space
        self.encoder = nn.Linear(input_dim, hidden_dim)

        # Processor: GNN layers to propagate information
        # Using GCNConv. We will use edge weights from edge_attr.
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Decoder: MoE to predict state delta (e.g. change in pos, vel)
        # We predict 6 dims: delta_pos (3) + delta_vel (3)
        self.decoder = MixtureOfExperts(num_experts, hidden_dim, output_dim, k=2)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.encoder(x))

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Predicts the delta dynamics.
        """
        # Encode
        h = self.encode(x)

        # Process (GNN)
        # GCNConv expects edge_weight as 1D tensor usually.
        # Our edge_attr is [type, weight]. Index 1 is weight.
        edge_weight = None
        if edge_attr is not None and edge_attr.numel() > 0:
             if edge_attr.size(1) >= 2:
                edge_weight = edge_attr[:, 1]

        h = torch.relu(self.conv1(h, edge_index, edge_weight))
        h = torch.relu(self.conv2(h, edge_index, edge_weight))

        # Decode
        delta = self.decode(h)
        return delta

    def step(self, state: Any, action: Optional[Any] = None) -> Any:
        """
        Advance the world state by one step.
        state: PyG Data object or compatible object with x, edge_index, edge_attr
        """
        # Clone state to avoid in-place modification side effects
        if hasattr(state, 'clone'):
            state = state.clone()

        x, edge_index, edge_attr = state.x, state.edge_index, state.edge_attr

        # Predict delta
        delta = self.forward(x, edge_index, edge_attr)

        # Apply residual connection
        # delta has 6 dims (d_pos, d_vel). x has 15 dims.
        # We update pos (0:3) and vel (3:6).

        # Ensure we don't break gradient flow if training
        # But here we are doing assignment.

        # Construct new x
        # x is [NumNodes, 15]
        # delta is [NumNodes, 6]

        new_pos = x[:, 0:3] + delta[:, 0:3]
        new_vel = x[:, 3:6] + delta[:, 3:6]

        # Reassemble
        # x[:, 6:] remains same

        next_x = torch.cat([new_pos, new_vel, x[:, 6:]], dim=1)

        state.x = next_x
        return state
