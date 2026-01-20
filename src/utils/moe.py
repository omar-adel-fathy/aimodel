import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) with Top-K Gating.
    This module routes inputs to a subset of experts (Top-K) based on a learned gating mechanism.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.k = min(k, num_experts)
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Experts: Ideally these could be larger networks.
        # Using Linear layers as building blocks for the physics experts.
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, input_dim * 2),
                nn.ReLU(),
                nn.Linear(input_dim * 2, output_dim)
            ) for _ in range(num_experts)
        ])

        # Gating Network
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Forward pass with Top-K routing.
        Args:
            x: Input tensor of shape [batch_size, input_dim]
        Returns:
            Output tensor of shape [batch_size, output_dim]
        """
        gate_logits = self.gate(x) # [batch, num_experts]

        # Select Top-K experts
        # indices: [batch, k]
        # weights: [batch, k] (logits)
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.k, dim=-1)

        # Normalize weights across the k selected experts
        top_k_weights = F.softmax(top_k_logits, dim=-1)

        # Initialize output
        final_output = torch.zeros(x.size(0), self.output_dim, device=x.device)

        # Aggregate expert outputs
        # This implementation iterates through the top-k selections.
        # For each rank (1st best, 2nd best...), we find which expert was chosen and compute.
        for i in range(self.k):
            expert_idx_for_rank = top_k_indices[:, i] # [batch] - which expert is the i-th best
            weight_for_rank = top_k_weights[:, i].unsqueeze(1) # [batch, 1]

            # Process batches by expert to avoid executing all experts for all inputs
            for e_idx in range(self.num_experts):
                # Mask for inputs where expert e_idx is the i-th choice
                mask = (expert_idx_for_rank == e_idx)
                if mask.any():
                    # Select inputs for this expert
                    selected_inputs = x[mask]

                    # Compute expert output
                    expert_output = self.experts[e_idx](selected_inputs)

                    # Add weighted contribution to final output
                    final_output[mask] += expert_output * weight_for_rank[mask]

        return final_output
