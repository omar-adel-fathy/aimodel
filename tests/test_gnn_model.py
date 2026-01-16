import unittest
import torch
from torch_geometric.data import Data
from src.world_model.gnn_model import GNNWorldModel

class TestGNNModel(unittest.TestCase):
    def test_forward_pass(self):
        input_dim = 15
        hidden_dim = 32
        # Use k=2 and num_experts=2 to ensure all experts are used and receive gradients
        model = GNNWorldModel(input_dim=input_dim, hidden_dim=hidden_dim, num_experts=2, k=2)

        # Create a simple graph with 2 nodes and 1 edge
        x = torch.randn(2, input_dim)
        edge_index = torch.tensor([[0], [1]], dtype=torch.long)
        edge_attr = torch.randn(1, 2) # Arbitrary edge attr

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        output = model(data)

        self.assertEqual(output.shape, (2, input_dim))

        # Check gradient flow
        loss = output.sum()
        loss.backward()

        for name, param in model.named_parameters():
             # It's possible some bias is not used if inputs are zero etc but unlikely with randn
             # However, in MoE, if we use all experts, they should all have grad.
             if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Parameter {name} has no gradient")

if __name__ == '__main__':
    unittest.main()
