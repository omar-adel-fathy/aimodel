import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from src.utils.moe import SparseMoE

class GNNEncoder(MessagePassing):
    """
    Encodes the spatial graph state using Message Passing.
    Input: Node features (15 dim) + Edge features.
    Output: Latent node embeddings.
    """
    def __init__(self, node_in_dim: int, edge_in_dim: int, hidden_dim: int):
        super().__init__(aggr='add')

        # Encoder for node features
        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Encoder for edge features
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Message passing update function
        self.update_net = nn.Sequential(
            nn.Linear(2 * hidden_dim + hidden_dim, hidden_dim), # node_i + node_j + edge
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        # x: [num_nodes, node_in_dim]
        # edge_index: [2, num_edges]
        # edge_attr: [num_edges, edge_in_dim]

        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)

        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        # Construct message: concat source node, target node, and edge feature
        # x_i: target, x_j: source
        input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        return self.update_net(input)


class TemporalTransformer(nn.Module):
    """
    Models temporal dependencies using a Transformer Encoder.
    """
    def __init__(self, input_dim: int, num_heads: int, num_layers: int, dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim, nhead=num_heads, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_encoder = nn.Linear(1, input_dim) # Simple position embedding for time steps

    def forward(self, x):
        # x: [batch_size, seq_len, input_dim]
        # Usually for graph nodes, we might treat nodes independently or flatten.
        # Here we assume x is [num_nodes, seq_len, embedding_dim]

        # Add positional encoding (time)
        seq_len = x.size(1)
        # Create time indices 0..T-1
        times = torch.arange(seq_len, device=x.device).float().unsqueeze(0).unsqueeze(2) # [1, seq_len, 1]
        x = x + self.pos_encoder(times)

        output = self.transformer_encoder(x)
        return output


class MoEDecoder(nn.Module):
    """
    Decodes latent dynamics into state updates using Sparse MoE.
    """
    def __init__(self, input_dim: int, output_dim: int, num_experts: int, hidden_dim: int, k: int = 2):
        super().__init__()
        self.moe = SparseMoE(num_experts, input_dim, output_dim, hidden_dim, k)

    def forward(self, x):
        # x: [batch_size, input_dim] (e.g. latent state of nodes)
        return self.moe(x)
