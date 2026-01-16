import torch
import unittest
from src.utils.moe import MixtureOfExperts

class TestMoE(unittest.TestCase):
    def test_moe_forward(self):
        batch_size = 10
        input_dim = 16
        output_dim = 8
        num_experts = 4
        k = 2

        model = MixtureOfExperts(num_experts, input_dim, output_dim, k=k)
        x = torch.randn(batch_size, input_dim)
        output = model(x)

        self.assertEqual(output.shape, (batch_size, output_dim))

        # Check if gradients flow
        loss = output.sum()
        loss.backward()

        # Check if parameters have grad
        for param in model.parameters():
            self.assertIsNotNone(param.grad)

    def test_moe_k1(self):
        batch_size = 5
        input_dim = 10
        output_dim = 5
        num_experts = 3
        k = 1

        model = MixtureOfExperts(num_experts, input_dim, output_dim, k=k)
        x = torch.randn(batch_size, input_dim)
        output = model(x)
        self.assertEqual(output.shape, (batch_size, output_dim))

if __name__ == '__main__':
    unittest.main()
