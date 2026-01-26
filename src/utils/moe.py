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
        Forward pass with Sparse Top-K routing.
        """
        # Calculate gating scores
        gate_logits = self.gate(x)  # [batch_size, num_experts]

        # Select Top-K experts
        weights, indices = torch.topk(gate_logits, self.k, dim=-1)
        weights = F.softmax(weights, dim=-1) # Normalize weights for the selected experts

        # Initialize output
        # We assume x is [batch_size, input_dim]
        # output will be [batch_size, output_dim]
        # We need to execute the selected experts.
        # For efficiency in a simple implementation without complex scattering,
        # we can just loop over k (since k is usually small like 1 or 2).

        batch_size = x.size(0)
        output = torch.zeros(batch_size, self.experts[0].out_features, device=x.device)

        for i in range(self.k):
            # Get the index of the i-th expert for each sample
            expert_indices = indices[:, i] # [batch_size]
            w = weights[:, i].unsqueeze(1) # [batch_size, 1]

            # This part is a bit tricky to vectorize efficiently without a full sparse dispatcher
            # but for a "turbo-charged" prototype, we can mask or use a loop.
            # A common simple way: iterate over all experts and mask.
            # But that defeats the purpose of sparsity if we run all.
            # However, since PyTorch ModuleList doesn't support "forward with index",
            # true computational sparsity requires specific CUDA kernels or torch.gather/scatter tricks.
            # Given the constraints, I'll use a masked approach which is semantically correct
            # but might not save FLOPs in this naive python implementation unless we use specific expert masks.

            # Alternative: Since we want to "turbo-charge" and follow best practices (V-MoE ideas),
            # let's try to be slightly smarter.
            # Actually, standard PyTorch implementation often just masks for simplicity unless scale is huge.

            # Let's do the "iterate over experts" approach but only add contributions where relevant.
            # This is O(N_experts * Batch) which is same as dense.
            # To be truly sparse we'd need to group by expert.

            # Let's implement the "Group by Expert" strategy for true sparsity.
            pass

        # Re-implementation for true sparsity (batch-wise)
        # 1. We have indices [batch, k] indicating which experts each sample uses.
        # 2. We can flatten this to a list of (sample_idx, expert_idx).
        # 3. Sort by expert_idx to group samples for each expert.
        # 4. Run expert forward on its batch subset.
        # 5. Scatter back.

        # However, for this task, code readability and correctness with existing tooling is key.
        # Let's stick to a robust implementation.

        final_output = torch.zeros(batch_size, self.experts[0].out_features, device=x.device)

        # Dense implementation of sparse logic (computes everything but zeroes out non-top-k):
        # This is often used in smaller models or when not using specialized kernels.
        # But wait, the prompt asked for "scaling & efficiency".
        # Let's try to implement the loop over experts where we only process relevant indices.

        for expert_idx, expert_layer in enumerate(self.experts):
            # Find which samples selected this expert
            # indices is [batch, k]
            mask = (indices == expert_idx).any(dim=-1) # [batch]
            if mask.any():
                selected_x = x[mask]
                expert_out = expert_layer(selected_x)

                # We need to know the weight for this expert for these samples
                # We need to find *where* in top-k this expert appeared to get the weight.
                # This is getting complicated.
                pass

        # Let's revert to a simpler weighted sum of selected experts using gathering.
        # We will iterate 0..k-1.

        results = torch.zeros(batch_size, self.experts[0].out_features, device=x.device)

        for i in range(self.k):
            expert_idx_for_k = indices[:, i] # [batch]
            w_for_k = weights[:, i].unsqueeze(1) # [batch, 1]

            # We have different experts for different samples in this 'k' slice.
            # Naive loop over batch is slow.
            # Correct approach without custom kernels:
            # We have to run the expert corresponding to the index.
            # Since experts are separate nn.Linears, we can't easily batch this
            # unless we use a single weight matrix of shape [num_experts, in, out].
            # IF we convert ModuleList to a single parameter tensor, we can use bmm.

            # BUT, to keep it compatible with standard nn.Modules (maybe experts are MLPs later),
            # let's use the mask approach which iterates over experts.
            pass

        # Redoing the loop for clarity and correctness:

        combined_output = torch.zeros(batch_size, self.experts[0].out_features, device=x.device)

        # Iterate over all experts (Num Experts)
        # For each expert, find samples that send to it.
        for idx, expert in enumerate(self.experts):
            # Check if this expert is in the top-k for any sample
            # indices: [batch, k]
            mask = (indices == idx) # [batch, k] boolean mask
            batch_mask = mask.any(dim=-1) # [batch] boolean indicating if sample uses this expert

            if batch_mask.any():
                # Inputs for this expert
                inp = x[batch_mask]
                out = expert(inp) # [num_selected, out_dim]

                # We need to add this output to the correct samples, weighted.
                # Get weights:
                # We need to gather the weight corresponding to this expert.
                # mask has True where expert 'idx' was selected.
                # weights has the actual weight values at those positions.
                # We select weights[mask] -> this flattens it.
                # Wait, if an expert is selected multiple times (not possible in top-k), we'd sum.
                # Here it appears at most once per sample.

                # Get the weight for this expert for the selected samples
                # mask is [batch, k]. weights is [batch, k].
                # We want a tensor of shape [batch] (or [num_selected]) with the weight.

                # Since we filter by batch_mask, let's filter weights and indices too.
                w_subset = weights[batch_mask] # [num_selected, k]
                mask_subset = mask[batch_mask] # [num_selected, k]

                # select the specific weight
                expert_weights = w_subset[mask_subset] # [num_selected]

                # Weighted output
                weighted_out = out * expert_weights.unsqueeze(1)

                # Add to combined_output
                # We need to scatter add or just index add.
                # indices to update:
                batch_indices = torch.nonzero(batch_mask).squeeze(1)
                combined_output.index_add_(0, batch_indices, weighted_out)

        return combined_output
