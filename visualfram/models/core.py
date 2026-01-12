import torch
import torch.nn as nn
from visualfram.models.gnn_encoder import GNNEncoder
from visualfram.models.temporal_transformer import TemporalTransformer
from visualfram.models.moe_decoder import MoEDecoder

class VisualFramCore(nn.Module):
    def __init__(self, input_dim=15, hidden_dim=64, output_dim=15, seq_len=10):
        super(VisualFramCore, self).__init__()

        self.encoder = GNNEncoder(input_dim, hidden_dim, hidden_dim)
        self.transformer = TemporalTransformer(d_model=hidden_dim, nhead=4, num_layers=2)
        # Output dim is same as input dim (predicting next state)
        self.decoder = MoEDecoder(hidden_dim, output_dim, num_experts=3, k=1)

    def forward(self, batch_graphs):
        # Input: List of Data objects (graphs) over time?
        # Or a single Batch object where time is handled manually?

        # For MVP training, let's assume we get:
        # x_seq: [batch_size (nodes), seq_len, input_dim]
        # edge_index_seq: List of edge_indices for each step?

        # Simplification: Assume edges are static or we re-compute them.
        # But GNN needs edge_index.

        # Let's define forward signature:
        # x_seq: [num_nodes, seq_len, input_dim]
        # edge_index: [2, num_edges] (Assumption: static graph topology for the short window or passed explicitly)

        # For dynamic graphs (objects moving), edges change.
        # So we should encode each frame individually.
        pass

    def forward_sequence(self, x_seq, edge_index_seq):
        """
        x_seq: [seq_len, num_nodes, input_dim]
        edge_index_seq: List of [2, num_edges] for each frame
        """
        seq_len, num_nodes, _ = x_seq.size()

        embeddings = []
        for t in range(seq_len):
            xt = x_seq[t]
            edge_index = edge_index_seq[t]
            emb = self.encoder(xt, edge_index) # [num_nodes, hidden_dim]
            embeddings.append(emb)

        # Stack: [num_nodes, seq_len, hidden_dim]
        embeddings = torch.stack(embeddings, dim=1)

        # Transformer
        # Input: [num_nodes, seq_len, hidden_dim]
        trans_out = self.transformer(embeddings)

        # Take the last time step output to predict next state
        last_out = trans_out[:, -1, :] # [num_nodes, hidden_dim]

        # MoE Decoder
        prediction = self.decoder(last_out) # [num_nodes, output_dim]

        return prediction
