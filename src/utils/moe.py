import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) implementation with Top-K gating.
    Efficiently routes inputs to the top-k experts.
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
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        batch_size = x.size(0)

        # Compute gating scores
        gate_logits = self.gate(x) # (batch_size, num_experts)

        # Compute probabilities for all experts to ensure gradient flow
        gate_probs = F.softmax(gate_logits, dim=-1)

        # Select top-k experts based on probabilities
        # weights: (batch_size, k) - probabilities of the selected experts
        # indices: (batch_size, k) - indices of the selected experts
        weights, indices = torch.topk(gate_probs, self.k, dim=-1)

        # Normalize weights for the selected experts so they sum to 1
        # (This is standard in some MoE implementations, but optional.
        #  If k=1, this makes weight 1.0 which kills gradient if we just use the normalized value.
        #  However, Switch Transformer uses the raw probability 'p' as the weight.
        #  Let's re-normalize only if k > 1 to preserve probability magnitude for k=1)
        if self.k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)

        # Initialize output
        output_dim = self.experts[0].out_features
        final_output = torch.zeros(batch_size, output_dim, device=x.device)

        # Iterate over all experts and compute only for relevant samples
        for i, expert in enumerate(self.experts):
            # Find which samples selected expert 'i'
            # (indices == i) returns a boolean tensor of shape (batch_size, k)
            # nonzero() returns indices where condition is true: (sample_idx, k_idx)
            batch_indices = (indices == i).nonzero(as_tuple=True)

            if batch_indices[0].numel() > 0:
                row_idx = batch_indices[0] # The batch indices that selected this expert
                col_idx = batch_indices[1] # The position in top-k (0..k-1)

                # Select input for this expert
                selected_input = x[row_idx]

                # Compute expert output
                expert_output = expert(selected_input)

                # Get corresponding weights
                selected_weights = weights[row_idx, col_idx].unsqueeze(-1) # (N_selected, 1)

                # Accumulate weighted output
                final_output.index_add_(0, row_idx, selected_weights * expert_output)

        return final_output
