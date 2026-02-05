import unittest
from unittest.mock import MagicMock, patch
import torch
from torch_geometric.data import Data
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestDiffusersRenderer(unittest.TestCase):
    def setUp(self):
        self.renderer = DiffusersRenderer(device='cpu')

    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    def test_render_image(self, mock_sd_pipeline):
        # Setup mock
        mock_pipeline_instance = MagicMock()
        mock_sd_pipeline.from_pretrained.return_value = mock_pipeline_instance
        # Mock .to() to return self (common pattern in torch modules)
        mock_pipeline_instance.to.return_value = mock_pipeline_instance

        # Mock generation output
        mock_image = MagicMock()
        mock_output = MagicMock()
        mock_output.images = [mock_image]
        mock_pipeline_instance.return_value = mock_output

        # Create dummy world state
        x = torch.zeros(1, 15)
        state = Data(x=x)

        # Run
        image = self.renderer.render_image(state, "A test prompt")

        # Verify
        mock_sd_pipeline.from_pretrained.assert_called_once()
        mock_pipeline_instance.assert_called_once()
        args, kwargs = mock_pipeline_instance.call_args
        self.assertIn("A test prompt", args[0])
        self.assertEqual(image, mock_image)

    @patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline')
    def test_render_video(self, mock_video_pipeline):
        # Setup mock
        mock_pipeline_instance = MagicMock()
        mock_video_pipeline.from_pretrained.return_value = mock_pipeline_instance
        mock_pipeline_instance.to.return_value = mock_pipeline_instance

        # Mock generation output
        mock_frames = [MagicMock(), MagicMock()]
        mock_output = MagicMock()
        mock_output.frames = mock_frames
        mock_pipeline_instance.return_value = mock_output

        # Create dummy trajectory
        x1 = torch.zeros(1, 15)
        x2 = torch.zeros(1, 15)
        x2[0, 0] = 1.0 # Moved
        traj = [Data(x=x1), Data(x=x2)]

        # Run
        frames = self.renderer.render_video(traj, "A test video prompt")

        # Verify
        mock_video_pipeline.from_pretrained.assert_called_once()
        mock_pipeline_instance.assert_called_once()
        args, kwargs = mock_pipeline_instance.call_args
        self.assertIn("A test video prompt", args[0])
        # Check that description was appended
        self.assertIn("moving", args[0]) # Should detect movement
        self.assertEqual(frames, mock_frames)

    def test_describe_state(self):
        # Test the description logic
        x = torch.tensor([[1.0, 0.0, 0.0, 0,0,0, 0, 0, 0,0,0,0, 1.0, 0.0, 0.0]]) # Pos at 1,0,0, Color Red
        state = Data(x=x)
        desc = self.renderer._describe_state(state)
        self.assertIn("position (1.0, 0.0, 0.0)", desc)
        self.assertIn("color (1.0, 0.0, 0.0)", desc)

    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    def test_custom_model_id(self, mock_sd_pipeline):
        # Test initialization with custom model ID
        custom_id = "my-custom/model"
        renderer = DiffusersRenderer(device='cpu', image_model_id=custom_id)

        mock_pipeline_instance = MagicMock()
        mock_sd_pipeline.from_pretrained.return_value = mock_pipeline_instance
        mock_pipeline_instance.to.return_value = mock_pipeline_instance
        mock_pipeline_instance.return_value.images = [MagicMock()]

        # Trigger load
        renderer.render_image(Data(x=torch.zeros(1, 15)), "prompt")

        # Verify passed ID
        mock_sd_pipeline.from_pretrained.assert_called_with(custom_id, torch_dtype=torch.float32)

if __name__ == '__main__':
    unittest.main()
