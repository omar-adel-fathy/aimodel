import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from src.world_model.base import BaseWorldModel

class MixtureOfExperts(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts=4, k=1):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.gate = nn.Linear(input_dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Linear(128, output_dim)
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        # x: [batch_size, input_dim]
        gate_logits = self.gate(x)

        # Apply softmax before topk as per requirements for gradient flow
        weights = F.softmax(gate_logits, dim=-1)

        # Top-k selection
        topk_weights, topk_indices = torch.topk(weights, self.k, dim=-1)

        # Normalize top-k weights so they sum to 1
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)

        batch_size = x.size(0)
        output_dim = self.experts[0][-1].out_features
        output = torch.zeros(batch_size, output_dim, device=x.device)

        for i in range(self.k):
            expert_idx = topk_indices[:, i] # [batch_size]
            weight = topk_weights[:, i].unsqueeze(1) # [batch_size, 1]

            for e_idx in range(self.num_experts):
                mask = (expert_idx == e_idx)
                if mask.any():
                    # Select inputs routed to this expert at this k-th position
                    selected_input = x[mask]
                    expert_output = self.experts[e_idx](selected_input)

                    # Add weighted contribution to output
                    contribution = expert_output * weight[mask]
                    output[mask] += contribution

        return output

class GNNWorldModel(BaseWorldModel, nn.Module):
    def __init__(self, input_dim=15, hidden_dim=64, output_dim=15, num_layers=2):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.decoder = MixtureOfExperts(hidden_dim, output_dim)

    def forward(self, x, edge_index, edge_attr=None):
        x_enc = self.encode(x)

        # Edge weights from edge_attr if available
        # Expecting edge_attr to be [N, 2] where index 1 is weight
        edge_weight = None
        if edge_attr is not None and edge_attr.size(1) > 1:
            edge_weight = edge_attr[:, 1]

        for conv in self.convs:
            x_enc = conv(x_enc, edge_index, edge_weight)
            x_enc = F.relu(x_enc)

        delta = self.decode(x_enc)
        return delta

    def step(self, state, action=None):
        """
        Advance the world state by one step using the GNN dynamics.
        state: torch_geometric.data.Data object
        """
        delta = self.forward(state.x, state.edge_index, state.edge_attr)

        # Residual update
        next_x = state.x + delta

        state.x = next_x
        return state

    def encode(self, observation):
        return self.encoder(observation)

    def decode(self, state):
        return self.decoder(state)
