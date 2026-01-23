import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) implementation with Top-K gating.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.k = min(k, num_experts)
        self.experts = nn.ModuleList([
            nn.Linear(input_dim, output_dim) for _ in range(num_experts)
        ])
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Forward pass with Top-K routing.
        """
        # Shape: [batch_size, num_experts]
        gate_logits = self.gate(x)

        # Calculate routing weights and select top-k experts
        # Shape: [batch_size, k] for values and indices
        top_k_logits, top_k_indices = gate_logits.topk(self.k, dim=-1)

        # Normalize weights for the selected experts
        top_k_weights = F.softmax(top_k_logits, dim=-1)

        # Prepare output tensor
        batch_size = x.size(0)
        output = torch.zeros(batch_size, self.experts[0].out_features, device=x.device, dtype=x.dtype)

        # Iterate over each of the k selected experts
        for i in range(self.k):
            # For each k-th selection
            indices = top_k_indices[:, i] # [batch_size]
            weights = top_k_weights[:, i].unsqueeze(1) # [batch_size, 1]

            # Aggregate outputs from relevant experts
            for expert_idx, expert in enumerate(self.experts):
                # Identify batch elements that selected this expert at rank i
                mask = (indices == expert_idx)
                if mask.any():
                    selected_inputs = x[mask]
                    expert_output = expert(selected_inputs)
                    output[mask] += weights[mask] * expert_output

        return output
