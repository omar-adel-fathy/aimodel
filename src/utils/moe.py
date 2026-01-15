import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) module with Top-K gating.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, top_k: int = 1):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.top_k = top_k

        # Gating network
        self.gate = nn.Linear(input_dim, num_experts)

        # Experts
        self.experts = nn.ModuleList([
            nn.Linear(input_dim, output_dim) for _ in range(num_experts)
        ])

    def forward(self, x):
        """
        Forward pass with Top-K routing.
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        Returns:
            output: Output tensor of shape (batch_size, output_dim)
        """
        batch_size = x.size(0)

        # Gating scores
        gate_logits = self.gate(x) # (batch, num_experts)

        # Calculate routing weights
        routing_weights = F.softmax(gate_logits, dim=-1) # (batch, num_experts)

        # Select Top-K experts
        topk_weights, topk_indices = torch.topk(routing_weights, self.top_k, dim=-1)

        # Normalize weights for the selected experts
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # Prepare sparse weights matrix for easy indexing
        sparse_weights = torch.zeros(batch_size, self.num_experts, device=x.device, dtype=x.dtype)
        sparse_weights.scatter_(1, topk_indices, topk_weights) # (batch, num_experts)

        final_output = torch.zeros(batch_size, self.output_dim, device=x.device, dtype=x.dtype)

        # Iterate over experts and process only assigned samples
        for expert_idx in range(self.num_experts):
            # weights for this expert across batch
            expert_weights = sparse_weights[:, expert_idx] # (batch,)

            # mask where weight > 0 (meaning this expert was selected in top-k)
            mask = expert_weights > 0

            if mask.any():
                selected_input = x[mask]
                expert_output = self.experts[expert_idx](selected_input)

                # Add to final output
                final_output[mask] += expert_weights[mask].unsqueeze(1) * expert_output

        return final_output
