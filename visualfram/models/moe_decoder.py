import torch
import torch.nn as nn
import torch.nn.functional as F

class MoEDecoder(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts=3, k=1):
        super(MoEDecoder, self).__init__()
        self.num_experts = num_experts
        self.k = k # Top-k experts

        # Gating network
        self.gate = nn.Linear(input_dim, num_experts)

        # Experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, output_dim)
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        # x: [num_nodes, input_dim] (embedding at last timestep)

        # Compute gating weights
        gate_logits = self.gate(x) # [num_nodes, num_experts]
        weights, indices = torch.topk(gate_logits, self.k, dim=-1)
        weights = F.softmax(weights, dim=-1)

        # Gather expert outputs

        # Naive implementation of MoE for clarity (can be optimized with gather/scatter)
        # Iterate over all experts, mask out those not selected
        # Or iterate over batch and select.

        # Vectorized approach:
        # We need to evaluate specific experts for specific rows.
        # Simple MVP: Evaluate all experts, then mask. (Not computationally efficient but correct logic for MVP)

        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1) # [num_nodes, num_experts, output_dim]

        # Create a mask for selected experts
        # indices is [num_nodes, k]

        # Expand weights to match output dim
        # weights: [num_nodes, k] -> [num_nodes, k, 1]
        weights = weights.unsqueeze(-1)

        # Gather selected expert outputs
        # We need to gather from dim 1 based on indices
        # index expansion: [num_nodes, k, output_dim]
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, expert_outputs.size(-1))

        selected_expert_outputs = torch.gather(expert_outputs, 1, indices_expanded)

        # Weighted sum
        output = (selected_expert_outputs * weights).sum(dim=1)

        return output
