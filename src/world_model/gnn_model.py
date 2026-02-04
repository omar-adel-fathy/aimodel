import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from src.world_model.base import BaseWorldModel
from typing import Any

class MixtureOfExperts(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts=4, k=1):
        super().__init__()
        self.k = k
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, output_dim)
            ) for _ in range(num_experts)
        ])
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        # x: [batch_size, input_dim]
        gate_logits = self.gate(x) # [batch_size, num_experts]

        # Memory Requirement: Softmax BEFORE topk
        gate_probs = F.softmax(gate_logits, dim=-1)

        weights, indices = torch.topk(gate_probs, self.k, dim=-1) # [batch_size, k]

        # Normalize weights so they sum to 1 over k selected experts
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

        final_output = torch.zeros(x.size(0), self.experts[0][-1].out_features, device=x.device)

        # Iterate over experts to vectorize computation
        for i, expert in enumerate(self.experts):
            # Check which batch items selected this expert
            # indices: [B, k]
            # We verify if 'i' is present in each row of 'indices'

            # Create a mask for where expert i is selected
            # Since k is small (e.g. 1 or 2), we can iterate k

            for k_idx in range(self.k):
                # indices[:, k_idx] is the index of the expert selected at rank k_idx
                selected_mask = (indices[:, k_idx] == i) # [B]

                if selected_mask.any():
                    # Calculate expert output for these samples
                    # We compute expert(x) for the subset to save compute?
                    # Or compute all and mask? Sparse MoE usually computes only subset.

                    subset_x = x[selected_mask]
                    expert_out = expert(subset_x) # [Subset_B, out_dim]

                    # Weight for this expert at this rank
                    subset_weights = weights[selected_mask, k_idx].unsqueeze(1) # [Subset_B, 1]

                    final_output[selected_mask] += subset_weights * expert_out

        return final_output

class GNNWorldModel(BaseWorldModel, nn.Module):
    def __init__(self, input_dim=15, hidden_dim=64, output_dim=15):
        super().__init__()
        self.encoder = GCNConv(input_dim, hidden_dim)
        self.dynamics = MixtureOfExperts(hidden_dim, output_dim)

    def encode(self, x, edge_index, edge_attr):
        # Extract edge weight (2nd dimension, index 1)
        edge_weight = None
        if edge_attr is not None and edge_attr.numel() > 0:
             if edge_attr.dim() > 1 and edge_attr.shape[1] > 1:
                edge_weight = edge_attr[:, 1]
             elif edge_attr.dim() == 1:
                # Handle case where edge_attr might be just weights or just types (though implementation says 2D)
                pass

        return self.encoder(x, edge_index, edge_weight=edge_weight)

    def step(self, state: Any, action: Any = None) -> Any:
        # State is a Data object
        x = state.x
        edge_index = state.edge_index
        edge_attr = state.edge_attr

        encoded = self.encode(x, edge_index, edge_attr)
        encoded = F.relu(encoded)

        delta = self.dynamics(encoded)

        next_x = x + delta

        # Return updated state
        next_state = state.clone()
        next_state.x = next_x
        return next_state

    def decode(self, state: Any) -> Any:
        return state.x
