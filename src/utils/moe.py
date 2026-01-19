import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) with Top-K gating.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 2):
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
        Args:
            x: Input tensor [batch_size, input_dim]
        Returns:
            Output tensor [batch_size, output_dim]
        """
        # Compute gating logits
        gate_logits = self.gate(x) # [batch, num_experts]

        # Calculate probabilities
        weights = F.softmax(gate_logits, dim=-1)

        # Select Top-K experts
        top_k_weights, top_k_indices = torch.topk(weights, self.k, dim=-1)

        # Normalize weights so they sum to 1
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        # Initialize output
        batch_size = x.size(0)
        output_dim = self.experts[0].out_features
        final_output = torch.zeros(batch_size, output_dim, device=x.device, dtype=x.dtype)

        # We process the batch. A more efficient implementation would group by expert
        # to exploit parallelism, but for simplicity/clarity we iterate through k.

        for i in range(self.k):
            expert_indices = top_k_indices[:, i] # [batch]
            expert_weights = top_k_weights[:, i].unsqueeze(1) # [batch, 1]

            # This part is a bit tricky to vectorize efficiently without scatter/gather
            # or grouped GEMM. We'll do a simple mask-based approach which is okay for small scale.

            for expert_idx in range(self.num_experts):
                # Create a mask for inputs assigned to this expert at rank i
                mask = (expert_indices == expert_idx)
                if mask.any():
                    selected_inputs = x[mask]
                    expert_output = self.experts[expert_idx](selected_inputs)

                    # Add to final output: weight * expert_output
                    # We need to scatter this back.
                    # Or simpler:
                    final_output[mask] += expert_weights[mask] * expert_output

        return final_output
