import unittest
from unittest.mock import MagicMock, patch
import torch
from torch_geometric.data import Data
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestDiffusersRenderer(unittest.TestCase):
    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    @patch('src.rendering.diffusers_renderer.DiffusionPipeline')
    def test_render_image(self, mock_diffusion_pipeline, mock_sd_pipeline):
        # Setup mocks
        mock_pipe_instance = MagicMock()
        mock_sd_pipeline.from_pretrained.return_value = mock_pipe_instance
        mock_pipe_instance.to.return_value = mock_pipe_instance

        # Mock output of pipeline
        mock_image = MagicMock()
        mock_pipe_instance.return_value.images = [mock_image]

        renderer = DiffusersRenderer(device="cpu")

        # Create dummy state
        x = torch.randn(3, 15)
        state = Data(x=x)

        image = renderer.render_image(state, "A futuristic city")

        # Verify calls
        mock_sd_pipeline.from_pretrained.assert_called_once()
        mock_pipe_instance.assert_called_once()

        # Check if prompt was enhanced
        args, _ = mock_pipe_instance.call_args
        self.assertIn("containing 3 objects", args[0])
        self.assertEqual(image, mock_image)

    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    @patch('src.rendering.diffusers_renderer.DiffusionPipeline')
    def test_render_video(self, mock_diffusion_pipeline, mock_sd_pipeline):
        # Setup mocks
        mock_video_pipe = MagicMock()
        mock_diffusion_pipeline.from_pretrained.return_value = mock_video_pipe
        mock_video_pipe.to.return_value = mock_video_pipe

        mock_frames = [MagicMock(), MagicMock()]
        mock_video_pipe.return_value.frames = mock_frames

        renderer = DiffusersRenderer(device="cpu")

        trajectory = [Data(x=torch.randn(3, 15)) for _ in range(5)]
        frames = renderer.render_video(trajectory, "A car moving")

        mock_diffusion_pipeline.from_pretrained.assert_called_once()
        mock_video_pipe.assert_called_once()
        self.assertEqual(frames, mock_frames)

if __name__ == '__main__':
    unittest.main()
