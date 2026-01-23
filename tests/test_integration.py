import unittest
from unittest.mock import MagicMock, patch
import torch
import numpy as np
import sys
import os

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer
from PIL import Image

class TestIntegration(unittest.TestCase):
    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    def test_full_pipeline(self, mock_pipeline_cls):
        # Setup mock to avoid download
        mock_pipeline_instance = MagicMock()

        # When from_pretrained().to() is called, return our controlled instance
        # mock_pipeline_cls.from_pretrained(...) returns a mock (Mock1)
        # Mock1.to(...) returns mock_pipeline_instance
        mock_pipeline_cls.from_pretrained.return_value.to.return_value = mock_pipeline_instance

        # Mock the __call__ of the instance to return a result with .images
        mock_result = MagicMock()
        mock_result.images = [Image.new('RGB', (512, 512), 'blue')]
        mock_pipeline_instance.return_value = mock_result

        # 1. Setup Scene
        scene = SceneGraph()
        scene.add_object('obj1', {
            'pos': [0.0, 0.0, 0.0],
            'vel': [1.0, 0.0, 0.0],
            'color': [1.0, 0.0, 0.0], # Red
            'radius': 0.5
        })
        scene.add_object('obj2', {
            'pos': [2.0, 0.0, 0.0],
            'vel': [-1.0, 0.0, 0.0],
            'color': [0.0, 0.0, 1.0], # Blue
            'radius': 0.5
        })
        scene.add_relation('obj1', 'obj2', 'collision', {'weight': 1.0})

        # Convert to geometric
        state = scene.to_torch_geometric()
        self.assertEqual(state.x.shape[0], 2)

        # 2. Setup World Model
        model = GNNWorldModel(input_dim=15, hidden_dim=16, output_dim=15, num_experts=2)

        # 3. Simulate step
        next_state = model.step(state)
        self.assertEqual(next_state.x.shape, state.x.shape)

        # 4. Render
        # This will use the mock pipeline if diffusers is installed
        renderer = DiffusersRenderer()
        image = renderer.render_image(next_state, "Two spheres colliding")

        self.assertIsInstance(image, Image.Image)
        self.assertEqual(image.size, (512, 512))

        # 5. Render Video (Trajectory)
        trajectory = [state, next_state]
        frames = renderer.render_video(trajectory, "Two spheres colliding video")
        self.assertEqual(len(frames), 2)

    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    def test_renderer_fallback(self, mock_pipeline_cls):
        # Simulate loading failure
        mock_pipeline_cls.from_pretrained.side_effect = OSError("No internet")

        # 1. Setup Scene (minimal)
        scene = SceneGraph()
        scene.add_object('obj1', {'pos': [0.0, 0.0, 0.0], 'radius': 0.5})
        state = scene.to_torch_geometric()

        # 2. Render
        renderer = DiffusersRenderer()
        # Pipeline should be None
        self.assertIsNone(renderer.pipeline)

        image = renderer.render_image(state, "prompt")

        # Should return a layout image
        self.assertIsInstance(image, Image.Image)
        self.assertEqual(image.size, (512, 512))

        # Verify it has content (center pixel should be the object color)
        # Default color is [0.5, 0.5, 0.5] -> (127, 127, 127)
        center_pixel = image.getpixel((256, 256))
        self.assertEqual(center_pixel, (127, 127, 127))

if __name__ == '__main__':
    unittest.main()
