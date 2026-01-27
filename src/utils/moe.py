import torch
import torch.nn as nn

class MixtureOfExperts(nn.Module):
    """
    Mixture of Experts (MoE) with Top-K gating.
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
        Forward pass with Top-K gating.
        """
        # Compute gating logits
        gate_logits = self.gate(x)
        # Apply Softmax
        weights = torch.softmax(gate_logits, dim=-1)

        # Select Top-K
        # topk_weights: [batch_size, k]
        # topk_indices: [batch_size, k]
        topk_weights, topk_indices = torch.topk(weights, self.k, dim=-1)

        # Normalize the weights so they sum to 1 over the k experts
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # Initialize output
        # Assuming all experts have the same output dimension
        expert_out_dim = self.experts[0].out_features
        output = torch.zeros(x.size(0), expert_out_dim, device=x.device, dtype=x.dtype)

        # Iterate over the k selected experts
        for i in range(self.k):
            expert_idx = topk_indices[:, i] # [Batch]
            weight_val = topk_weights[:, i].unsqueeze(1) # [Batch, 1]

            # Efficiently batch process per expert
            unique_experts = torch.unique(expert_idx)
            for u_idx in unique_experts:
                mask = (expert_idx == u_idx)
                if mask.any():
                    # Compute expert output only for relevant samples
                    curr_expert_out = self.experts[u_idx](x[mask])
                    output[mask] += weight_val[mask] * curr_expert_out

        return output
