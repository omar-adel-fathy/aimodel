import torch
import pytest
from torch_geometric.data import Data
from src.world_model.gnn_model import GNNWorldModel

def test_gnn_world_model_init():
    model = GNNWorldModel(input_dim=15, hidden_dim=32, output_dim=15)
    assert isinstance(model, GNNWorldModel)

def test_gnn_world_model_step():
    input_dim = 15
    hidden_dim = 32
    num_nodes = 10

    model = GNNWorldModel(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=input_dim)

    # Create dummy data
    x = torch.randn(num_nodes, input_dim)
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)

    next_state = model.step(data)

    assert isinstance(next_state, Data)
    assert next_state.x.shape == (num_nodes, input_dim)
    assert next_state.edge_index.shape == edge_index.shape
    assert not torch.isnan(next_state.x).any()

def test_gnn_world_model_forward():
    input_dim = 10
    hidden_dim = 20
    num_nodes = 5

    model = GNNWorldModel(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=input_dim)
    x = torch.randn(num_nodes, input_dim)
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)

    output = model(data)
    assert output.shape == (num_nodes, input_dim)
