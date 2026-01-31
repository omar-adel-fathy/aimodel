import unittest
from unittest.mock import MagicMock, patch
import torch
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer
from PIL import Image

class TestIntegration(unittest.TestCase):
    def test_full_pipeline(self):
        # 1. Scene Graph
        scene = SceneGraph()
        scene.add_object("obj1", {
            "position": [0.0, 0.0, 0.0],
            "velocity": [0.1, 0.0, 0.0],
            "color": [1.0, 0.0, 0.0] # Red
        })
        scene.add_object("obj2", {
            "position": [1.0, 0.0, 0.0],
            "velocity": [-0.1, 0.0, 0.0],
            "color": [0.0, 0.0, 1.0] # Blue
        })
        scene.add_relation("obj1", "obj2", "proximity")

        data = scene.to_torch_geometric()

        self.assertEqual(data.x.shape[0], 2)
        self.assertEqual(data.edge_index.shape[1], 1) # Directed edge 1->2

        # 2. World Model
        # Initialize small model
        world_model = GNNWorldModel(input_dim=15, hidden_dim=8, num_experts=2, k=1)

        # Run step
        next_state = world_model.step(data)

        self.assertEqual(next_state.x.shape, data.x.shape)
        # Ensure state updated (delta added)
        # Since weights are random, it's unlikely delta is exactly 0.
        self.assertFalse(torch.allclose(next_state.x, data.x))

        # 3. Renderer
        # Patch DIFFUSERS_AVAILABLE to ensure we test the logic path
        with patch('src.rendering.diffusers_renderer.DIFFUSERS_AVAILABLE', True):
            renderer = DiffusersRenderer()

            # Mock pipeline
            mock_pipeline = MagicMock()
            mock_image = Image.new('RGB', (10, 10))
            mock_pipeline.return_value.images = [mock_image]
            mock_pipeline.to.return_value = mock_pipeline # Mock .to(device)

            # Inject mock pipeline
            renderer.image_pipeline = mock_pipeline

            # Test render_image
            prompt = "A cinematic shot"
            img = renderer.render_image(next_state, prompt)

            self.assertIsInstance(img, Image.Image)

            # Check prompt conditioning
            args, _ = mock_pipeline.call_args
            prompt_used = args[0]
            self.assertIn(prompt, prompt_used)
            # Check for object descriptions
            self.assertIn("red object", prompt_used)
            self.assertIn("blue object", prompt_used)
            # Check coordinates in prompt (values change due to random GNN init)
            self.assertIn("red object at (", prompt_used)

if __name__ == '__main__':
    unittest.main()
