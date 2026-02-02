import unittest
from unittest.mock import MagicMock, patch
import torch
from PIL import Image
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestDiffusersRenderer(unittest.TestCase):
    def setUp(self):
        self.renderer = DiffusersRenderer(device='cpu')

    @patch('diffusers.StableDiffusionPipeline')
    def test_render_image(self, mock_pipeline_cls):
        # Mock pipeline
        mock_pipeline = MagicMock()
        # Mock .to() to return self
        mock_pipeline.to.return_value = mock_pipeline
        # Mock __call__ to return object with images attribute
        mock_output = MagicMock()
        mock_output.images = [Image.new('RGB', (10, 10))]
        mock_pipeline.return_value = mock_output

        mock_pipeline_cls.from_pretrained.return_value = mock_pipeline

        # Mock world state
        mock_state = MagicMock()
        mock_state.x = torch.randn(2, 15)

        img = self.renderer.render_image(mock_state, "test prompt")

        self.assertIsInstance(img, Image.Image)
        mock_pipeline.assert_called_once()

    @patch('diffusers.TextToVideoSDPipeline')
    def test_render_video(self, mock_pipeline_cls):
        mock_pipeline = MagicMock()
        mock_pipeline.to.return_value = mock_pipeline
        mock_output = MagicMock()
        mock_output.frames = [[Image.new('RGB', (10, 10))]] # List of list of images
        mock_pipeline.return_value = mock_output

        mock_pipeline_cls.from_pretrained.return_value = mock_pipeline

        # Better mock trajectory
        s1 = MagicMock()
        s1.x = torch.zeros(2, 15)
        s2 = MagicMock()
        s2.x = torch.zeros(2, 15)
        mock_trajectory = [s1, s2]

        frames = self.renderer.render_video(mock_trajectory, "test prompt")

        self.assertIsInstance(frames, list)
        self.assertIsInstance(frames[0], Image.Image)

    def test_render_schematic(self):
        mock_state = MagicMock()
        # Create a tensor for x that supports numpy conversion
        mock_state.x = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])

        img = self.renderer._render_schematic(mock_state)
        self.assertIsInstance(img, Image.Image)

if __name__ == '__main__':
    unittest.main()
