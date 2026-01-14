import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseMoE(nn.Module):
    """
    Sparse Mixture of Experts (MoE) with Top-K gating.
    This implementation efficiently routes inputs to only the top-k experts.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.k = k

        # Experts
        self.experts = nn.ModuleList([
            nn.Linear(input_dim, output_dim) for _ in range(num_experts)
        ])

        # Gating network
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Forward pass with Top-K routing.
        x: [batch_size, input_dim]
        """
        batch_size = x.shape[0]

        # 1. Gating
        gate_logits = self.gate(x)  # [batch, num_experts]

        # Get top-k experts
        # indices: [batch, k], values: [batch, k]
        weights, indices = torch.topk(gate_logits, self.k, dim=-1)
        weights = F.softmax(weights, dim=-1) # Normalize weights for the selected experts

        # 2. Routing and Computation
        # Initialize output
        final_output = torch.zeros(batch_size, self.output_dim, device=x.device)

        # We can optimize this by grouping inputs for each expert,
        # but a simple loop over experts or batch items works for clarity/MVP.
        # For efficiency with large batches, we should scatter/gather.
        # Here is a mask-based approach which is better than iterating batch.

        # Create a mask for each expert: [batch, k] == expert_idx -> [batch]
        for i in range(self.num_experts):
            # Find which samples in the batch selected expert 'i'
            # indices contains expert IDs. We look for where 'i' appears in indices.
            mask = (indices == i) # [batch, k]

            # If this expert is used by any sample
            if mask.any():
                # We need to accumulate contributions.
                # Since a sample can select the same expert multiple times (unlikely with topk on unique logits but possible conceptually if we allowed replacement),
                # usually topk returns unique indices.

                # Get the relevant inputs
                # We sum over the k dimension if an expert is selected multiple times (it shouldn't be).
                # Actually, simpler loop:

                # Identify batch indices that use expert i
                batch_indices, k_indices = torch.where(mask)

                if len(batch_indices) > 0:
                    selected_inputs = x[batch_indices] # [num_selected, input_dim]
                    expert_output = self.experts[i](selected_inputs) # [num_selected, output_dim]

                    # Weight the output
                    # weights[batch_indices, k_indices] gives the weight for this expert assignment
                    selected_weights = weights[batch_indices, k_indices].unsqueeze(-1) # [num_selected, 1]
                    weighted_output = expert_output * selected_weights

                    # Scatter add to final output
                    final_output.index_add_(0, batch_indices, weighted_output)

        return final_output
