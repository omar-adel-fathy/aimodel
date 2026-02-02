import unittest
import torch
from src.world_model.gnn_model import GNNWorldModel, MixtureOfExperts
from torch_geometric.data import Data

class TestGNNModel(unittest.TestCase):
    def test_moe_forward(self):
        input_dim = 16
        output_dim = 16
        moe = MixtureOfExperts(input_dim, output_dim, num_experts=2, k=1)

        x = torch.randn(4, input_dim)
        out = moe(x)
        self.assertEqual(out.shape, (4, output_dim))

    def test_gnn_step(self):
        model = GNNWorldModel(input_dim=15, hidden_dim=32, output_dim=15)

        # Create dummy data
        x = torch.randn(10, 15)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long).t()
        edge_attr = torch.randn(2, 2)

        state = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        next_state = model.step(state)

        self.assertEqual(next_state.x.shape, (10, 15))
        # Ensure residual update happened (unlikely to be exactly same unless delta is 0)
        self.assertFalse(torch.allclose(next_state.x, x))

if __name__ == '__main__':
    unittest.main()
