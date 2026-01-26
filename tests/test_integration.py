import unittest
from unittest.mock import MagicMock, patch
import torch
from PIL import Image
import sys
import os

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):

    def setUp(self):
        # Setup a simple scene
        self.scene = SceneGraph()
        self.scene.add_object("obj1", {"position": [0, 0, 0], "color": [1, 0, 0]})
        self.scene.add_object("obj2", {"position": [1, 1, 0], "color": [0, 1, 0]})
        self.scene.add_relation("obj1", "obj2", relation_type=1, weight=0.5)

        self.world_model = GNNWorldModel(input_dim=15, hidden_dim=16, num_experts=2, k=1)

    def test_world_model_step(self):
        """Test the GNN World Model stepping."""
        data = self.scene.to_torch_geometric()
        next_state = self.world_model.step(data)

        self.assertEqual(next_state.x.shape, data.x.shape)
        self.assertFalse(torch.equal(next_state.x, data.x), "State should update")

    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    @patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline')
    def test_renderer_mocked(self, mock_video_pipe, mock_image_pipe):
        """Test renderer with mocked pipelines."""
        # Setup mocks
        mock_image_pipe_instance = MagicMock()
        mock_image_pipe.from_pretrained.return_value = mock_image_pipe_instance
        mock_image_pipe_instance.scheduler.config = {}
        # Return a fake image
        mock_image_pipe_instance.return_value.images = [Image.new('RGB', (64, 64))]

        mock_video_pipe_instance = MagicMock()
        mock_video_pipe.from_pretrained.return_value = mock_video_pipe_instance
        mock_video_pipe_instance.scheduler.config = {}
        # Return fake frames
        mock_video_pipe_instance.return_value.frames = [Image.new('RGB', (64, 64))] * 5

        renderer = DiffusersRenderer(device="cpu")

        data = self.scene.to_torch_geometric()

        # Test Image Render
        img = renderer.render_image(data, "A red sphere")
        self.assertIsInstance(img, Image.Image)

        # Test Video Render
        trajectory = [data] * 5
        frames = renderer.render_video(trajectory, "Moving red sphere")
        self.assertEqual(len(frames), 5)
        self.assertIsInstance(frames[0], Image.Image)

    def test_renderer_fallback(self):
        """Test renderer falling back to schematic when loading fails."""
        # Force ImportError or OSError behavior by patching
        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline') as mock_pipe:
            mock_pipe.from_pretrained.side_effect = OSError("No internet")

            renderer = DiffusersRenderer(device="cpu")

            data = self.scene.to_torch_geometric()
            img = renderer.render_image(data, "prompt")

            self.assertTrue(renderer.use_fallback)
            self.assertIsInstance(img, Image.Image)
            # Check if it looks like a schematic (white background default)
            self.assertEqual(img.getpixel((0, 0)), (255, 255, 255))

if __name__ == '__main__':
    unittest.main()
