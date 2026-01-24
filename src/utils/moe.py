import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) with Top-K gating.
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
        x: [batch_size, input_dim]
        """
        gate_logits = self.gate(x)  # [batch_size, num_experts]

        # Get top-k experts
        # weights: [batch_size, k], indices: [batch_size, k]
        weights, indices = torch.topk(gate_logits, self.k, dim=-1)
        weights = F.softmax(weights, dim=-1)

        batch_size = x.size(0)
        # Use the first expert to determine output dtype and device
        output_dim = self.experts[0].out_features
        final_output = torch.zeros(batch_size, output_dim, device=x.device, dtype=x.dtype)

        # Iterate over all experts
        for expert_idx, expert_layer in enumerate(self.experts):
            # mask: [batch_size, k] boolean indicating if expert_idx is selected
            mask = (indices == expert_idx)

            # Find batch indices where this expert is selected
            # batch_indices: indices of samples that selected this expert
            # k_ranks: which "slot" (0 to k-1) the expert occupies for that sample
            batch_indices, k_ranks = torch.where(mask)

            if len(batch_indices) > 0:
                # Select inputs for this expert
                selected_inputs = x[batch_indices]

                # Compute expert output
                expert_out = expert_layer(selected_inputs) # [num_selected, output_dim]

                # Get corresponding gating weights
                selected_weights = weights[batch_indices, k_ranks].unsqueeze(1) # [num_selected, 1]

                # Accumulate weighted output
                # index_add_ adds to the rows specified by batch_indices
                final_output.index_add_(0, batch_indices, expert_out * selected_weights)

        return final_output
