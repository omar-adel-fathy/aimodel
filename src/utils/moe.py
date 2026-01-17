import torch
import torch.nn as nn
import torch.nn.functional as F

class TopKGate(nn.Module):
    """
    Top-K Gating mechanism for Mixture of Experts.
    """
    def __init__(self, input_dim: int, num_experts: int, k: int = 2):
        super().__init__()
        self.k = k
        self.linear = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Returns:
            top_k_indices: Indices of the top-k experts.
            top_k_gates: Softmax weights for the top-k experts.
        """
        logits = self.linear(x)
        top_k_logits, top_k_indices = torch.topk(logits, self.k, dim=-1)

        # Softmax over the top-k logits
        top_k_gates = F.softmax(top_k_logits, dim=-1)

        return top_k_indices, top_k_gates

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) with Top-K Gating.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.k = min(k, num_experts)
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.experts = nn.ModuleList([
            nn.Linear(input_dim, output_dim) for _ in range(num_experts)
        ])
        self.gate = TopKGate(input_dim, num_experts, k=self.k)

    def forward(self, x):
        """
        Forward pass with sparse routing.
        """
        batch_size = x.size(0)

        # Get gating weights and indices: [batch_size, k]
        top_k_indices, top_k_gates = self.gate(x)

        # Initialize output
        results = torch.zeros(batch_size, self.output_dim, device=x.device)

        # Standard approach: Loop over experts
        for expert_idx in range(self.num_experts):
            # Find samples sent to this expert
            # mask: [batch_size, k] bool
            is_selected = (top_k_indices == expert_idx)
            batch_mask = is_selected.any(dim=1) # [batch_size]

            if batch_mask.any():
                # Inputs for this expert
                expert_input = x[batch_mask]
                expert_output = self.experts[expert_idx](expert_input)

                # Get the corresponding gate weight
                # Extract gates for these samples
                # top_k_gates[batch_mask] -> [num_selected, k]
                # is_selected[batch_mask] -> [num_selected, k] (one True per row)

                selected_gates = top_k_gates[batch_mask]
                selected_mask = is_selected[batch_mask]

                # gate_weight: [num_selected, 1]
                gate_weight = (selected_gates * selected_mask.float()).sum(dim=1, keepdim=True)

                # Accumulate
                results[batch_mask] += gate_weight * expert_output

        return results
