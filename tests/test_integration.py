import unittest
from unittest.mock import MagicMock, patch
import torch
import sys
import os

# Add src to path
sys.path.append(os.getcwd())

from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    def setUp(self):
        # Create a scene
        self.scene = SceneGraph()
        self.scene.add_object("obj1", {
            "pos": [0.0, 0.0, 0.0],
            "vel": [0.1, 0.0, 0.0],
            "radius": 0.5,
            "mass": 1.0,
            "orientation": [0,0,0,1],
            "color": [1.0, 0.0, 0.0]
        })
        self.scene.add_object("obj2", {
            "pos": [1.0, 0.0, 0.0],
            "vel": [-0.1, 0.0, 0.0],
            "radius": 0.5,
            "mass": 1.0,
            "orientation": [0,0,0,1],
            "color": [0.0, 0.0, 1.0]
        })
        self.scene.add_relation("obj1", "obj2", "proximity", {"weight": 0.5})

    def test_gnn_step(self):
        # Convert to PyG
        data = self.scene.to_torch_geometric()

        # Init model
        model = GNNWorldModel(input_dim=15, hidden_dim=16, output_dim=6, num_experts=2)

        # Run step
        next_state = model.step(data)

        self.assertEqual(next_state.x.shape, (2, 15))
        self.assertIsInstance(next_state.x, torch.Tensor)

    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    @patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline')
    def test_renderer(self, mock_video_pipe, mock_image_pipe):
        # Setup mocks
        mock_image_pipe_instance = MagicMock()
        # Mock .to() to return self
        mock_image_pipe_instance.to.return_value = mock_image_pipe_instance

        # Mock image output
        mock_image_output = MagicMock()
        mock_image_output.images = [MagicMock()] # A dummy image
        mock_image_pipe_instance.return_value = mock_image_output

        mock_image_pipe.from_pretrained.return_value = mock_image_pipe_instance


        mock_video_pipe_instance = MagicMock()
        mock_video_pipe_instance.to.return_value = mock_video_pipe_instance

        # Mock video output
        mock_video_output = MagicMock()
        mock_video_output.frames = [[MagicMock()]] # Batch of frames
        mock_video_pipe_instance.return_value = mock_video_output

        mock_video_pipe.from_pretrained.return_value = mock_video_pipe_instance

        # Init renderer with patched availability
        with patch('src.rendering.diffusers_renderer.DIFFUSERS_AVAILABLE', True):
            renderer = DiffusersRenderer(device='cpu')

            data = self.scene.to_torch_geometric()

            # Test Image
            img = renderer.render_image(data, "A test scene")
            self.assertTrue(mock_image_pipe.from_pretrained.called)
            self.assertIsNotNone(img)

            # Test Video
            trajectory = [data, data] # Dummy trajectory
            vid = renderer.render_video(trajectory, "A test video")
            self.assertTrue(mock_video_pipe.from_pretrained.called)
            self.assertIsInstance(vid, list)

    def test_renderer_fallback(self):
        # Test fallback when diffusers is missing or fails
        with patch('src.rendering.diffusers_renderer.DIFFUSERS_AVAILABLE', False):
            renderer = DiffusersRenderer()
            data = self.scene.to_torch_geometric()

            img = renderer.render_image(data, "test")
            self.assertEqual(img.size, (512, 512)) # Schematic size

            trajectory = [data]
            vid = renderer.render_video(trajectory, "test")
            self.assertEqual(len(vid), 1)
            self.assertEqual(vid[0].size, (512, 512))

if __name__ == '__main__':
    unittest.main()
