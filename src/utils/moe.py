import torch
import torch.nn as nn

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) implementation with Top-K gating.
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
        Forward pass with Sparse Top-K gating.
        """
        gate_logits = self.gate(x)

        # Softmax must be applied to the full set of gate logits BEFORE performing topk selection
        gate_probs = torch.softmax(gate_logits, dim=-1)

        # Select top-k experts
        weights, indices = torch.topk(gate_probs, self.k, dim=-1)

        # Initialize output
        # experts[0] is nn.Linear
        batch_size = x.size(0)
        output_dim = self.experts[0].out_features
        final_output = torch.zeros(batch_size, output_dim, device=x.device, dtype=x.dtype)

        # Sparse execution: Iterate over experts and only process samples that selected them
        for expert_idx, expert in enumerate(self.experts):
            # Find which samples selected this expert
            # indices shape: [batch, k]
            is_selected = (indices == expert_idx).any(dim=-1) # [batch]

            if is_selected.any():
                # Extract inputs for this expert
                selected_x = x[is_selected]

                # Run expert
                expert_out = expert(selected_x)

                # Get the weight for this expert for each selected sample
                # We sum over k in case an expert is somehow selected multiple times (unlikely with topk but safe)
                # or just to extract the value at the correct index.
                relevant_weights = (weights * (indices == expert_idx).float()).sum(dim=-1) # [batch]

                # Select weights for the active samples and reshape for broadcasting
                selected_weights = relevant_weights[is_selected].unsqueeze(-1)

                # Accumulate output
                final_output[is_selected] += expert_out * selected_weights

        return final_output
