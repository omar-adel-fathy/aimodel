import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from src.world_model.base import BaseWorldModel
from src.utils.moe import MixtureOfExperts

class GNNWorldModel(BaseWorldModel, nn.Module):
    """
    World Model using GNN for structural encoding and MoE for dynamics prediction.
    """
    def __init__(self, input_dim=15, hidden_dim=64, output_dim=15, num_experts=4, k=1):
        super().__init__()
        nn.Module.__init__(self)

        self.hidden_dim = hidden_dim

        # Encoder: Transform raw node features to latent
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Message Passing (Interaction)
        # Using GCNConv as the core GNN engine
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Dynamics Decoder (MoE)
        # Takes latent state -> predicts delta state
        # The MoE allows specialized experts for different object types or physics regimes.
        self.dynamics = MixtureOfExperts(num_experts, hidden_dim, output_dim, k=k)

    def forward(self, x, edge_index, edge_attr=None):
        # Encode
        h = self.encoder(x)

        # Message Passing
        # Use edge_attr if possible. GCNConv accepts edge_weight.
        edge_weight = None
        if edge_attr is not None and edge_attr.size(1) > 1:
            # Assuming index 1 is weight
            edge_weight = edge_attr[:, 1]

        h = self.conv1(h, edge_index, edge_weight)
        h = torch.relu(h)
        h = self.conv2(h, edge_index, edge_weight)
        h = torch.relu(h)

        # Predict dynamics (delta)
        delta = self.dynamics(h)

        return delta

    def step(self, state, action=None):
        """
        Advance the world state by one step.
        Args:
            state: PyTorch Geometric Data object (x, edge_index, edge_attr)
            action: Not used in this version.
        Returns:
            New state (x tensor) or Data object
        """
        x, edge_index, edge_attr = state.x, state.edge_index, state.edge_attr

        delta = self.forward(x, edge_index, edge_attr)

        # Residual update
        # We assume the model learns the delta (velocity * dt, etc.)
        next_x = x + delta

        # Return updated state tensor.
        # Ideally we return a new Data object, but for integration logic, just the feature tensor might be enough.
        # But to keep it compatible with the loop, we should update the Data object.
        state.x = next_x
        return state

    def encode(self, observation):
        """
        Encode raw observations (SceneGraph) into the internal world state (Data object).
        """
        if hasattr(observation, 'to_torch_geometric'):
            return observation.to_torch_geometric()
        return observation

    def decode(self, state):
        """
        Decode the state.
        """
        return state.x
