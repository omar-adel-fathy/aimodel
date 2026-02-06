import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Implementation of Sparse Mixture of Experts (MoE) with Top-K gating.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 1):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.experts = nn.ModuleList([
            nn.Linear(input_dim, output_dim) for _ in range(num_experts)
        ])
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Forward pass with Top-K routing.
        """
        # (batch_size, num_experts)
        gate_logits = self.gate(x)

        # Apply softmax to logits
        weights = F.softmax(gate_logits, dim=-1)

        # Select top-k experts
        # topk_weights: (batch_size, k)
        # topk_indices: (batch_size, k)
        topk_weights, topk_indices = torch.topk(weights, self.k, dim=-1)

        # Normalize weights so they sum to 1
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)

        batch_size = x.size(0)
        output = torch.zeros(batch_size, self.experts[0].out_features, device=x.device)

        # Sparse execution: Iterate over experts and only process relevant samples
        for expert_idx, expert_layer in enumerate(self.experts):
            # Find samples where this expert is one of the top-k
            # (batch_size, k) boolean mask
            is_selected = (topk_indices == expert_idx)

            # (batch_size,) boolean mask - True if this expert is used for this sample
            batch_mask = is_selected.any(dim=-1)

            if batch_mask.any():
                # Extract inputs for this expert
                selected_x = x[batch_mask]

                # Run expert
                expert_out = expert_layer(selected_x)

                # Get weights for this expert for the selected samples
                # (batch_size, k) * (batch_size, k) -> sum over k -> (batch_size,)
                # We select the weight corresponding to this expert index
                relevant_weights = (topk_weights * is_selected.float()).sum(dim=-1)

                # Filter for the current batch_mask and reshape
                relevant_weights = relevant_weights[batch_mask].unsqueeze(1)

                # Accumulate output
                output[batch_mask] += relevant_weights * expert_out

        return output
