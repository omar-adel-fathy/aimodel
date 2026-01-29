import unittest
import torch
import sys
import os
from PIL import Image
from unittest.mock import MagicMock, patch

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    def setUp(self):
        # Setup a simple scene
        self.scene = SceneGraph()
        self.scene.add_object('obj1', {'position': [0, 0, 0], 'velocity': [0.1, 0, 0], 'color': [1, 0, 0]})
        self.scene.add_object('obj2', {'position': [1, 1, 0], 'velocity': [-0.1, 0, 0], 'color': [0, 1, 0]})
        self.scene.add_relation('obj1', 'obj2', 'proximity', {'weight': 0.5})

        self.world_model = GNNWorldModel(input_dim=15, hidden_dim=16, output_dim=15, num_experts=2)
        self.renderer = DiffusersRenderer()

    def test_pipeline(self):
        # 1. Convert to PyG
        data = self.scene.to_torch_geometric()
        self.assertEqual(data.x.shape[0], 2)
        self.assertEqual(data.edge_index.shape[1], 1)

        # 2. Run World Model Step
        next_state = self.world_model.step(data)
        self.assertEqual(next_state.x.shape, data.x.shape)

        self.assertFalse(torch.isnan(next_state.x).any())

    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    @patch('src.rendering.diffusers_renderer.DiffusionPipeline')
    def test_rendering_mocked(self, mock_diffusion_pipeline, mock_sd_pipeline):
        # Mock the pipelines to avoid downloading models
        mock_image_pipe = MagicMock()
        # Ensure .to() returns the pipeline itself
        mock_image_pipe.to.return_value = mock_image_pipe

        mock_image_output = MagicMock()
        mock_image_output.images = [Image.new('RGB', (512, 512))]
        mock_image_pipe.return_value = mock_image_output
        mock_sd_pipeline.from_pretrained.return_value = mock_image_pipe

        mock_video_pipe = MagicMock()
        # Ensure .enable_model_cpu_offload() (if called) returns nothing or self, it's usually void but methods on mock return mock
        # We don't chain .to() for video pipe in implementation but enable_model_cpu_offload

        mock_video_output = MagicMock()
        mock_video_output.frames = [Image.new('RGB', (512, 512))] # Dummy video frames
        mock_video_pipe.return_value = mock_video_output
        # Need to mock scheduler attribute
        mock_video_pipe.scheduler.config = {}
        mock_diffusion_pipeline.from_pretrained.return_value = mock_video_pipe

        data = self.scene.to_torch_geometric()

        # Test Render Image
        img = self.renderer.render_image(data, "A scene")
        self.assertIsInstance(img, Image.Image)

        # Test Render Video
        trajectory = [data, data]
        video = self.renderer.render_video(trajectory, "A video")
        self.assertIsInstance(video, list)
        self.assertIsInstance(video[0], Image.Image)

    def test_rendering_fallback(self):
        # Ensure fallback works if pipelines fail to load (simulated by not mocking, but assuming timeout/fail)
        # However, calling it without mocks might hang again.
        # We'll explicitly set pipelines to None and simulate unavailability by patching Import?
        # Or just rely on the fact that if we don't mock, it tries to load.
        # To avoid timeout, we can patch `from_pretrained` to raise Exception immediately.

        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline.from_pretrained', side_effect=OSError("Network error")):
             data = self.scene.to_torch_geometric()
             img = self.renderer.render_image(data, "A scene")
             # Should fall back to layout
             self.assertIsInstance(img, Image.Image)
             # Layout images are black background by default in my impl
             self.assertEqual(img.getpixel((0,0)), (0, 0, 0))

    def test_moe_forward(self):
        # Test MoE specifically
        x = torch.randn(5, 16) # batch 5, hidden 16
        output = self.world_model.dynamics_decoder(x)
        self.assertEqual(output.shape, (5, 15))

if __name__ == '__main__':
    unittest.main()
