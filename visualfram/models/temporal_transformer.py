import torch
import torch.nn as nn

class TemporalTransformer(nn.Module):
    def __init__(self, d_model, nhead, num_layers):
        super(TemporalTransformer, self).__init__()

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        # x: [batch_size (nodes), seq_len, d_model]
        # We treat each node's history as a sequence

        output = self.transformer_encoder(x)
        return output
