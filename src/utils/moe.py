import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class Expert(nn.Module):
    """
    A simple expert network (Feed-Forward Network).
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture-of-Experts (MoE) layer with Top-K gating.
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_experts: int = 4, k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Experts
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, output_dim) for _ in range(num_experts)
        ])

        # Gating network
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        # 1. Gating scores
        gate_logits = self.gate(x) # (batch_size, num_experts)

        # 2. Top-K selection
        weights, indices = torch.topk(gate_logits, self.k, dim=-1)
        weights = F.softmax(weights, dim=-1) # Normalize weights for selected experts

        # 3. Compute expert outputs
        # This implementation iterates over experts which is not the most optimized for large scale but simple to understand.
        # For a truly sparse implementation, we would route inputs to specific experts.

        final_output = torch.zeros(x.size(0), self.output_dim, device=x.device)

        # Naive implementation: iterate over each sample (slow) or use masks
        # Better: iterate over k

        for i in range(self.k):
            expert_idx = indices[:, i] # (batch_size,)
            weight = weights[:, i].unsqueeze(1) # (batch_size, 1)

            # We need to route samples to the correct expert.
            # However, since experts are small here, we can just mask.
            # Or simpler: for each unique expert index, gather relevant inputs, run, scatter back.

            # Simplest for small num_experts: Run all experts, then mask.
            # But that defeats the purpose of "sparse" computation if we run all.
            # But implementing true sparse kernels is complex.
            # Let's stick to a loop over batch which is slow but correct, OR
            # Loop over experts and mask.

            for e_idx in range(self.num_experts):
                # Identify which samples selected expert e_idx as their i-th choice
                mask = (expert_idx == e_idx)
                if mask.any():
                    selected_inputs = x[mask]
                    expert_output = self.experts[e_idx](selected_inputs)

                    # Accumulate weighted output
                    # final_output[mask] += expert_output * weight[mask] # In-place update might be tricky with gradients

                    # We need to scatter add.
                    # Create a tensor of zeros with same shape as final_output, populate selected rows, then add.
                    # But weight[mask] is needed.

                    weighted_expert_output = expert_output * weight[mask]
                    final_output[mask] += weighted_expert_output

        return final_output
