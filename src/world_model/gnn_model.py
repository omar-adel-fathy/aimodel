import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv
from src.world_model.base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    World Model using GNN for physics/structure and MoE for dynamics.
    Uses NNConv to incorporate edge attributes (relation type, weight) into the physics.
    """
    def __init__(self, input_dim=15, hidden_dim=64, num_experts=4, k=1, edge_dim=2):
        super().__init__()
        nn.Module.__init__(self)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Encoder: Transform raw physical state to latent embedding
        self.node_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Processor: GNN for object interactions
        # Using NNConv which allows edge attributes to modulate messages (good for physics)
        # edge_nn maps edge_features -> input_dim * output_dim weights
        self.edge_nn1 = nn.Sequential(
            nn.Linear(edge_dim, 16),
            nn.ReLU(),
            nn.Linear(16, hidden_dim * hidden_dim)
        )
        self.gnn1 = NNConv(hidden_dim, hidden_dim, self.edge_nn1, aggr='mean')

        self.edge_nn2 = nn.Sequential(
            nn.Linear(edge_dim, 16),
            nn.ReLU(),
            nn.Linear(16, hidden_dim * hidden_dim)
        )
        self.gnn2 = NNConv(hidden_dim, hidden_dim, self.edge_nn2, aggr='mean')

        # Dynamics Decoder: MoE to predict state update
        self.moe = MixtureOfExperts(num_experts, hidden_dim, hidden_dim, k=k)

        # Final decoder to physical space (predicting residuals/deltas)
        self.state_decoder = nn.Linear(hidden_dim, input_dim)

    def encode(self, observation):
        """
        Encodes the observation (Data object) into latent node features.
        """
        x, edge_index, edge_attr = observation.x, observation.edge_index, observation.edge_attr
        h = self.node_encoder(x)
        return h, edge_index, edge_attr

    def step(self, state, action=None):
        """
        Predicts the next state given the current latent state and graph structure.
        state: tuple (h, edge_index, edge_attr)
        """
        h, edge_index, edge_attr = state

        # Message Passing (Processor)
        # Pass edge_attr to NNConv
        h = self.gnn1(h, edge_index, edge_attr)
        h = F.relu(h)
        h = self.gnn2(h, edge_index, edge_attr)
        h = F.relu(h)

        # Dynamics (MoE)
        delta_h = self.moe(h)
        h_next = h + delta_h

        # Decode to physical update
        delta_x = self.state_decoder(h_next)

        return delta_x

    def forward(self, data):
        """
        Forward pass for training.
        data: torch_geometric.data.Data
        """
        state = self.encode(data)
        delta_x = self.step(state)
        return data.x + delta_x

    def decode(self, state):
        return self.state_decoder(state)
