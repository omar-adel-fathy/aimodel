import torch
import torch.nn as nn
import torch.nn.functional as F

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

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        # (batch_size, num_experts)
        gate_logits = self.gate(x)

        # Select top-k experts
        # indices: (batch_size, k)
        # top_k_logits: (batch_size, k)
        top_k_logits, top_k_indices = gate_logits.topk(self.k, dim=-1)

        # Normalize weights across the top-k selections
        weights = F.softmax(top_k_logits, dim=-1)

        # Initialize output
        # Assuming output_dim is inferred from the first expert if not explicit,
        # but here we know it from init.
        output = torch.zeros(x.size(0), self.experts[0].out_features, device=x.device, dtype=x.dtype)

        # Naive sparse execution: iterate over experts
        # This is efficient if num_experts is large but k is small,
        # and batch size is large enough that experts get some utilization.
        for i, expert in enumerate(self.experts):
            # Find batch indices where this expert is in the top-k
            # (batch_size, k) == scalar -> (batch_size, k) mask
            mask = (top_k_indices == i)
            # (batch_size,) - true if expert i is used by this sample
            batch_mask = mask.any(dim=-1)

            if batch_mask.any():
                # Select inputs for this expert
                selected_x = x[batch_mask]

                # Compute expert output
                expert_out = expert(selected_x)

                # We need to add this to the correct place in the output, weighted.
                # The weight depends on WHICH of the k slots this expert occupied.
                # But simpler: we have 'weights' (batch, k) corresponding to 'top_k_indices'.

                # Let's map weights to the selected batch items.
                # mask[batch_mask] gives (selected_batch_size, k) boolean
                # weights[batch_mask] gives (selected_batch_size, k) values

                # We want to multiply expert_out by the weight for this expert.
                # If an expert is selected multiple times (unlikely with topk on unique logits, but possible logic),
                # usually it's once per sample.

                # weight_for_expert: (selected_batch_size, 1)
                # We extract the weight where mask is True.
                # Note: mask[batch_mask] has exactly one True per row if k=1.
                # If k>1, expert 'i' appears at most once in top_k_indices for a given row.

                # (selected_batch_size, k) * (selected_batch_size, k) -> sum over k to get (selected_batch_size,)
                w = (weights[batch_mask] * mask[batch_mask].float()).sum(dim=-1, keepdim=True)

                output[batch_mask] += w * expert_out

        return output
