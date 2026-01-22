import torch
import torch.nn as nn
import torch.nn.functional as F

class MixtureOfExperts(nn.Module):
    """
    Sparse Mixture of Experts (MoE) with Top-K Gating.
    """
    def __init__(self, num_experts: int, input_dim: int, output_dim: int, k: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        # Experts are MLPs
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            ) for _ in range(num_experts)
        ])
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Forward pass with Top-K routing.
        x: [batch_size, input_dim]
        """
        batch_size = x.size(0)
        gate_logits = self.gate(x)
        weights = F.softmax(gate_logits, dim=-1) # [batch, num_experts]

        # Select Top-K
        # If k > num_experts, clamp it
        k = min(self.k, self.num_experts)
        top_k_weights, top_k_indices = torch.topk(weights, k, dim=-1)

        # Re-normalize weights so they sum to 1 for the selected experts
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)

        # Initialize output
        # Use the output dimension of the first expert
        out_features = self.experts[0][-1].out_features
        output = torch.zeros(batch_size, out_features, device=x.device)

        for i in range(self.num_experts):
            # Identify samples that selected expert i
            # top_k_indices: [batch, k]
            # mask: [batch]
            mask = (top_k_indices == i).any(dim=-1)

            if mask.any():
                selected_x = x[mask]
                # Run the expert only on selected samples
                expert_out = self.experts[i](selected_x) # [subset_batch, out_dim]

                # Get the weight for this expert for the selected samples
                subset_indices = top_k_indices[mask] # [subset_batch, k]
                subset_weights = top_k_weights[mask] # [subset_batch, k]

                # Find which of the k slots holds expert i
                # col_mask: [subset_batch, k]
                col_mask = (subset_indices == i)

                # Extract the weights. Since an expert is selected at most once per sample,
                # we can mask and sum (or view).
                # subset_weights[col_mask] returns a 1D tensor of all weights.
                w = subset_weights[col_mask].view(-1, 1) # [subset_batch, 1]

                output[mask] += expert_out * w

        return output
