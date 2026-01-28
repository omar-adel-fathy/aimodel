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
        """
        gate_logits = self.gate(x)

        # Select Top-K experts
        # weights: [batch_size, k], indices: [batch_size, k]
        weights, indices = torch.topk(gate_logits, self.k, dim=-1)
        weights = torch.softmax(weights, dim=-1)

        # Initialize output
        # Assuming all experts have same output dim (guaranteed by __init__)
        output_dim = self.experts[0].out_features
        final_output = torch.zeros(x.size(0), output_dim, device=x.device)

        # Iterate over each rank of the top-k selection
        for k_idx in range(self.k):
            # The index of the expert selected at this rank for each sample
            selected_expert_indices = indices[:, k_idx]
            # The weight for this selection
            selected_weights = weights[:, k_idx].unsqueeze(1)

            # Iterate over all available experts to batch the computation
            for expert_idx, expert in enumerate(self.experts):
                # Find which samples selected this expert at this rank
                mask = (selected_expert_indices == expert_idx)

                if mask.any():
                    # Extract inputs for this expert
                    selected_input = x[mask]

                    # Run expert
                    expert_output = expert(selected_input)

                    # Accumulate weighted output
                    final_output[mask] += expert_output * selected_weights[mask]

        return final_output
