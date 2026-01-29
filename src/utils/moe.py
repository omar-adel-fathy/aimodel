import torch
import torch.nn as nn

class MixtureOfExperts(nn.Module):
    """
    Implementation of Sparse Mixture of Experts (MoE).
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
        # indices: [batch_size, k]
        # values: [batch_size, k]
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.k, dim=-1)

        # Normalize weights for the selected experts
        weights = torch.softmax(top_k_logits, dim=-1)

        # Initialize output
        # Assuming all experts have same output dim
        output_dim = self.experts[0].out_features
        output = torch.zeros(x.size(0), output_dim, device=x.device)

        # Combine expert outputs
        # We iterate through k selections
        for i in range(self.k):
            expert_idx = top_k_indices[:, i] # [batch_size]
            weight = weights[:, i].unsqueeze(1) # [batch_size, 1]

            # For each expert, find which samples routed to it at this rank
            for e_idx, expert in enumerate(self.experts):
                mask = (expert_idx == e_idx)
                if mask.any():
                    # Apply expert to selected samples
                    selected_input = x[mask]
                    expert_output = expert(selected_input)

                    # Accumulate weighted output
                    output[mask] += weight[mask] * expert_output

        return output
