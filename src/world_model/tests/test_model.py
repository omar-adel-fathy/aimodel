import torch
import unittest
from torch_geometric.data import Data
from src.world_model.model import VisualFramWorldModel

class TestVisualFramWorldModel(unittest.TestCase):
    def setUp(self):
        self.node_dim = 15
        self.edge_dim = 4
        self.hidden_dim = 32
        self.model = VisualFramWorldModel(
            node_dim=self.node_dim,
            edge_dim=self.edge_dim,
            hidden_dim=self.hidden_dim,
            num_experts=2,
            k=1
        )

    def test_forward_step(self):
        # Create a dummy graph
        num_nodes = 10
        num_edges = 20

        x = torch.randn(num_nodes, self.node_dim)
        edge_index = torch.randint(0, num_nodes, (2, num_edges))
        edge_attr = torch.randn(num_edges, self.edge_dim)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        # Run step
        next_state = self.model.step(data)

        # Verify output
        self.assertEqual(next_state.x.shape, (num_nodes, self.node_dim))
        self.assertIsNotNone(next_state.edge_index)
        self.assertIsNotNone(next_state.edge_attr)

    def test_moe_routing(self):
        # Verify that gradients flow (basic check that graph is connected)
        num_nodes = 5
        x = torch.randn(num_nodes, self.node_dim, requires_grad=True)
        edge_index = torch.randint(0, num_nodes, (2, 10))
        edge_attr = torch.randn(10, self.edge_dim)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        next_state = self.model.step(data)
        loss = next_state.x.sum()
        loss.backward()

        self.assertIsNotNone(x.grad)

if __name__ == '__main__':
    unittest.main()
