import unittest
import torch
import shutil
import os
import sys
from unittest.mock import MagicMock, patch
from src.scene import SceneGraph
from src.world_model import GNNWorldModel
from src.rendering import DiffusersRenderer
from PIL import Image

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.scene = SceneGraph()
        self.scene.add_object('obj1', {
            'pos': [0.0, 0.0, 0.0],
            'vel': [0.1, 0.0, 0.0],
            'radius': 0.5,
            'color': [1.0, 0.0, 0.0] # Red
        })
        self.scene.add_object('obj2', {
            'pos': [2.0, 0.0, 0.0],
            'vel': [-0.1, 0.0, 0.0],
            'radius': 0.5,
            'color': [0.0, 0.0, 1.0] # Blue
        })
        self.scene.add_relation('obj1', 'obj2', 'collision', {'weight': 1.0})

    def test_pipeline_with_mocks(self):
        """Test the full pipeline with mocked diffusion models."""
        # 1. Scene to Graph Data
        data = self.scene.to_torch_geometric()
        self.assertEqual(data.x.shape[0], 2)
        self.assertEqual(data.x.shape[1], 15)
        self.assertEqual(data.edge_index.shape[1], 1) # 1 edge

        # 2. World Model Step
        model = GNNWorldModel(input_dim=15, hidden_dim=32, num_experts=2, k=1)
        next_state = model.step(data)

        self.assertIsNotNone(next_state)
        self.assertEqual(next_state.x.shape, data.x.shape)

        # 3. Renderer with Mocks
        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline') as mock_sd, \
             patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline') as mock_vid:

            # Setup mock returns
            mock_sd_instance = MagicMock()
            mock_sd.from_pretrained.return_value = mock_sd_instance
            mock_sd_instance.to.return_value = mock_sd_instance
            # Mock the __call__ return value
            mock_sd_instance.return_value.images = [MagicMock()]

            mock_vid_instance = MagicMock()
            mock_vid.from_pretrained.return_value = mock_vid_instance
            mock_vid_instance.to.return_value = mock_vid_instance
            # Mock video frames return
            mock_vid_instance.return_value.frames = [MagicMock(), MagicMock()]

            renderer = DiffusersRenderer()

            # Test Render Image
            img = renderer.render_image(next_state, "test prompt")
            self.assertIsNotNone(img)
            self.assertEqual(img, mock_sd_instance.return_value.images[0])

            # Test Render Video (trajectory)
            trajectory = [data, next_state]
            video = renderer.render_video(trajectory, "test prompt")
            self.assertEqual(len(video), 2)

    def test_renderer_fallback(self):
        """Test renderer behavior when models fail to load."""
        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline') as mock_sd, \
             patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline') as mock_vid:

            # Simulate loading failure
            mock_sd.from_pretrained.side_effect = OSError("No network")
            mock_vid.from_pretrained.side_effect = OSError("No network")

            renderer = DiffusersRenderer()
            self.assertIsNone(renderer.image_pipeline)
            self.assertIsNone(renderer.video_pipeline)

            # Should fall back to schematic
            data = self.scene.to_torch_geometric()
            img = renderer.render_image(data, "prompt")
            self.assertIsNotNone(img)
            # Check if it is a PIL Image
            self.assertIsInstance(img, Image.Image)

            # Video fallback
            trajectory = [data, data]
            frames = renderer.render_video(trajectory, "prompt")
            self.assertEqual(len(frames), 2)
            self.assertIsInstance(frames[0], Image.Image)

if __name__ == '__main__':
    unittest.main()
