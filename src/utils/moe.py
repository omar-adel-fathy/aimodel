import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) with Top-K gating.
    Scales efficiently by routing samples to only a subset of experts.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 1):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.k = k

        # Experts - using ModuleList for flexibility
        self.experts = nn.ModuleList([
            nn.Linear(input_dim, output_dim) for _ in range(num_experts)
        ])

        # Gating network
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Forward pass with Top-K routing.

        Args:
            x: Input tensor of shape [batch_size, input_dim]

        Returns:
            Output tensor of shape [batch_size, output_dim]
        """
        # Calculate gate logits: [batch_size, num_experts]
        gate_logits = self.gate(x)

        # Top-K selection
        # weights: [batch_size, k], indices: [batch_size, k]
        # Using simple softmax over top-k logits for weighting
        top_k_logits, indices = torch.topk(gate_logits, self.k, dim=-1)
        weights = F.softmax(top_k_logits, dim=-1)

        # Output buffer
        output = torch.zeros(x.size(0), self.output_dim, device=x.device)

        # Iterate over all experts
        for i in range(self.num_experts):
            # Find which samples in the batch selected expert i
            # mask is [batch_size, k]
            mask = (indices == i)

            if mask.any():
                # Get batch indices where this expert is used
                batch_idx, k_idx = torch.where(mask)

                # Select inputs for this expert
                selected_inputs = x[batch_idx]

                # Compute expert output
                expert_out = self.experts[i](selected_inputs)

                # Get corresponding gating weights
                w = weights[batch_idx, k_idx].unsqueeze(1)

                # Add weighted expert output to final output
                # We use index_add_ to handle the case where multiple experts contribute to the same output row
                output.index_add_(0, batch_idx, w * expert_out)

        return output
