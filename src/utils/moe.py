import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) implementation.
    Uses Top-K gating to route inputs to specific experts.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 1):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.experts = nn.ModuleList([
            nn.Linear(input_dim, output_dim) for _ in range(num_experts)
        ])
        # Gating network
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Forward pass with Top-K routing.
        """
        # x: [batch_size, input_dim]

        # 1. Compute gating scores
        gate_logits = self.gate(x) # [batch_size, num_experts]

        # 2. Select Top-K experts
        weights, indices = torch.topk(gate_logits, self.k, dim=-1)
        weights = F.softmax(weights, dim=-1) # Normalize weights for the selected experts

        # 3. Compute output
        # For simplicity in this implementation (batch-wise), we can compute all experts
        # (masked) or iterate. For efficiency in real systems, we'd use scatter/gather.
        # Here we iterate over k selected experts.

        output = torch.zeros(x.shape[0], self.experts[0].out_features, device=x.device)

        for i in range(self.k):
            # Get the index of the i-th expert for each sample
            expert_idx = indices[:, i] # [batch_size]
            weight = weights[:, i].unsqueeze(1) # [batch_size, 1]

            # Since expert_idx varies per sample, efficient batching is tricky without scatter.
            # A simple but slower approach: mask per expert.
            for e_idx in range(self.num_experts):
                # Mask for samples that chose expert e_idx as their i-th choice
                mask = (expert_idx == e_idx)
                if mask.any():
                    selected_x = x[mask]
                    expert_out = self.experts[e_idx](selected_x)
                    # Add to output (weighted)
                    # We need to add to the correct rows.
                    output[mask] += weight[mask] * expert_out

        return output
