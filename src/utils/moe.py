import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseMoE(nn.Module):
    """
    Sparse Mixture of Experts (MoE) implementation.
    Uses Top-K gating to route inputs to a subset of experts.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, hidden_dim: int, k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.k = k

        # Experts: Simple MLPs
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            ) for _ in range(num_experts)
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
        batch_size = x.size(0)

        # 1. Gating
        gate_logits = self.gate(x) # [batch, num_experts]

        # 2. Top-K Selection
        # top_k_logits: [batch, k], top_k_indices: [batch, k]
        top_k_logits, top_k_indices = gate_logits.topk(self.k, dim=-1)
        top_k_weights = F.softmax(top_k_logits, dim=-1) # [batch, k]

        # 3. Expert Execution
        # Initialize output
        # Assuming all experts have the same output dimension
        final_output = torch.zeros(batch_size, self.experts[0][-1].out_features, device=x.device)

        # Iterate over all experts
        for expert_idx in range(self.num_experts):
            # Find which samples selected this expert
            # mask: [batch], True if expert_idx is in the top-k for that sample
            mask = (top_k_indices == expert_idx).any(dim=-1)

            if mask.any():
                # Select inputs for this expert
                selected_inputs = x[mask] # [num_selected, input_dim]

                # Run expert
                expert_output = self.experts[expert_idx](selected_inputs) # [num_selected, output_dim]

                # Find the weight for this expert for the selected samples
                # We need to find where expert_idx is in top_k_indices for each masked sample
                # indices_in_top_k: [num_selected] (values 0 to k-1)
                # This is tricky without a loop or expanded masking.

                # Let's simplify:
                # We can construct a weight matrix of shape [batch, num_experts] (mostly zeros)
                # and use it.

                # Alternative:
                # Iterate over k (rank).
                # For rank i (0 to k-1):
                #   expert_idx_for_rank = top_k_indices[:, i]
                #   weight_for_rank = top_k_weights[:, i]
                #   This still requires executing different experts for different samples in the batch.

                pass

        # Let's use the scattering approach which is cleaner.

        # Create a full weight matrix [batch, num_experts]
        # Scatter top_k_weights into it.
        full_weights = torch.zeros(batch_size, self.num_experts, device=x.device)
        full_weights.scatter_(1, top_k_indices, top_k_weights)

        # Now iterate experts again, but we have easy access to weights
        for expert_idx in range(self.num_experts):
             mask = (top_k_indices == expert_idx).any(dim=-1)

             if mask.any():
                 selected_inputs = x[mask]
                 expert_output = self.experts[expert_idx](selected_inputs)

                 # Get weights for these samples for this expert
                 # full_weights[mask, expert_idx] -> [num_selected]
                 w = full_weights[mask, expert_idx].unsqueeze(1) # [num_selected, 1]

                 # Add to final output
                 # We need to scatter-add or index-add.
                 # Since final_output is initialized to zero, we can index-add.
                 final_output[mask] += w * expert_output

        return final_output
