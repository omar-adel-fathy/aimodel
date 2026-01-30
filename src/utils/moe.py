import torch
import torch.nn as nn

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) with Top-K Gating.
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
        Only executes experts for the samples that select them.
        """
        batch_size = x.size(0)
        gate_logits = self.gate(x)

        # Select Top-K experts
        top_k_weights, top_k_indices = torch.topk(gate_logits, self.k, dim=-1)
        top_k_weights = torch.softmax(top_k_weights, dim=-1)

        # Create a full weight matrix [batch_size, num_experts] to simplify weight lookup
        full_weights = torch.zeros(batch_size, self.num_experts, device=x.device)
        full_weights.scatter_(1, top_k_indices, top_k_weights)

        output = torch.zeros(batch_size, self.experts[0].out_features, device=x.device)

        for i, expert in enumerate(self.experts):
            # Identify samples that selected this expert (weight > 0)
            mask = full_weights[:, i] > 0

            if mask.any():
                # Compute expert output only for selected samples
                expert_out = expert(x[mask])

                # Apply gating weight
                w = full_weights[mask, i].unsqueeze(1)
                output[mask] += w * expert_out

        return output
