import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from src.world_model.base import BaseWorldModel
from typing import Any, Optional

class MixtureOfExperts(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts=4, k=1, hidden_dim=64):
        super().__init__()
        self.k = k
        self.num_experts = num_experts

        # Gating network
        self.gate = nn.Linear(input_dim, num_experts)

        # Experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        # x shape: [batch_size, input_dim]
        gate_logits = self.gate(x)
        gate_probs = F.softmax(gate_logits, dim=-1)

        # Select top-k experts
        topk_probs, topk_indices = torch.topk(gate_probs, self.k, dim=-1)

        # Normalize top-k probabilities
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        output = torch.zeros(x.size(0), self.experts[0][-1].out_features, device=x.device)

        for i in range(self.k):
            idx = topk_indices[:, i] # Expert indices for kth selection
            prob = topk_probs[:, i].unsqueeze(-1)

            # This is a simple implementation where we iterate.
            # For massive scale, we'd use gather/scatter, but loop is fine for k=1 or 2.
            # Efficient implementation: Mask inputs for each expert.

            # Simple per-sample routing (slow but correct for logic)
            # A better vectorized approach:
            for e_idx in range(self.num_experts):
                mask = (idx == e_idx)
                if mask.any():
                    expert_out = self.experts[e_idx](x[mask])
                    output[mask] += prob[mask] * expert_out

        return output

class GNNWorldModel(BaseWorldModel, nn.Module):
    def __init__(self, node_input_dim=15, hidden_dim=64, output_dim=15, num_experts=4):
        super().__init__()
        self.node_input_dim = node_input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Encoder
        self.conv1 = GCNConv(node_input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics Decoder (MoE)
        # Predicts delta state (change in pos, vel, etc.)
        self.dynamics = MixtureOfExperts(hidden_dim, output_dim, num_experts=num_experts)

    def forward(self, x, edge_index, edge_attr=None):
        edge_weight = None
        if edge_attr is not None and edge_attr.size(1) >= 2:
             # Use the second dimension (weight) as edge weight
            edge_weight = edge_attr[:, 1]

        x_enc = self.conv1(x, edge_index, edge_weight=edge_weight)
        x_enc = F.relu(x_enc)
        x_enc = self.conv2(x_enc, edge_index, edge_weight=edge_weight)
        x_enc = F.relu(x_enc)

        delta = self.dynamics(x_enc)
        return delta

    def step(self, state: Any, action: Optional[Any] = None) -> Any:
        """
        Advance the world state by one step using the GNN.
        state is expected to be a PyTorch Geometric Data object.
        """
        if not isinstance(state, Data):
            raise ValueError("State must be a PyTorch Geometric Data object")

        # Run model
        self.eval() # Inference mode
        with torch.no_grad():
            delta = self.forward(state.x, state.edge_index, state.edge_attr)

        # Update state (residual connection)
        # Note: We create a new state to avoid mutating the original in place unexpectedly if not desired
        new_x = state.x + delta

        # Return new state
        new_state = Data(x=new_x, edge_index=state.edge_index, edge_attr=state.edge_attr)
        return new_state

    def encode(self, observation: Any) -> Any:
        # Already handled by SceneGraph.to_torch_geometric usually
        pass

    def decode(self, state: Any) -> Any:
        pass
