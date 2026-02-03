import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Implementation of Sparse Mixture of Experts (MoE) with Top-K Gating.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 1):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.k = k
        self.experts = nn.ModuleList([
            nn.Linear(input_dim, output_dim) for _ in range(num_experts)
        ])
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Forward pass with Top-K routing.
        x: [batch_size, input_dim]
        """
        gate_logits = self.gate(x) # [batch, num_experts]

        # Calculate routing weights
        weights = F.softmax(gate_logits, dim=-1)

        # Select Top-K experts
        # topk_weights: [batch, k], topk_indices: [batch, k]
        topk_weights, topk_indices = torch.topk(weights, self.k, dim=-1)

        # Normalize weights for the selected experts
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        output = torch.zeros(x.shape[0], self.output_dim, device=x.device)

        # Aggregate expert outputs efficiently
        # We iterate over the 'k' choices.
        for k_idx in range(self.k):
            indices = topk_indices[:, k_idx] # The expert index selected as k-th choice for each sample
            w = topk_weights[:, k_idx].unsqueeze(1) # The weight for that choice

            # Iterate through all experts to find which samples routed to them
            for expert_idx, expert in enumerate(self.experts):
                mask = (indices == expert_idx)
                if mask.any():
                    # Only compute for the relevant samples
                    selected_x = x[mask]
                    expert_out = expert(selected_x)
                    output[mask] += w[mask] * expert_out

        return output
