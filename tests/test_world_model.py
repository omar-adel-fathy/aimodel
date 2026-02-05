import unittest
import torch
from torch_geometric.data import Data
from src.world_model.gnn_model import GNNWorldModel, MixtureOfExperts

class TestGNNWorldModel(unittest.TestCase):
    def setUp(self):
        self.node_dim = 15
        self.hidden_dim = 32
        self.model = GNNWorldModel(node_input_dim=self.node_dim, hidden_dim=self.hidden_dim, output_dim=self.node_dim)

    def test_forward_shape(self):
        # Create dummy graph
        x = torch.randn(10, self.node_dim)
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
        edge_attr = torch.randn(4, 2) # [relation, weight]

        delta = self.model(x, edge_index, edge_attr)
        self.assertEqual(delta.shape, (10, self.node_dim))

    def test_step(self):
        x = torch.randn(10, self.node_dim)
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        edge_attr = torch.randn(2, 2)
        state = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        next_state = self.model.step(state)

        self.assertIsInstance(next_state, Data)
        self.assertEqual(next_state.x.shape, (10, self.node_dim))
        # Ensure it changed (random weights likely produce non-zero delta)
        self.assertFalse(torch.allclose(state.x, next_state.x))

    def test_moe_module(self):
        moe = MixtureOfExperts(input_dim=16, output_dim=8, num_experts=2, k=1)
        x = torch.randn(5, 16)
        out = moe(x)
        self.assertEqual(out.shape, (5, 8))

    def test_moe_multi_k(self):
        moe = MixtureOfExperts(input_dim=16, output_dim=8, num_experts=4, k=2)
        x = torch.randn(5, 16)
        out = moe(x)
        self.assertEqual(out.shape, (5, 8))

if __name__ == '__main__':
    unittest.main()
