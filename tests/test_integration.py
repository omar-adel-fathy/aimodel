import unittest
import torch
import numpy as np
from unittest.mock import MagicMock, patch
from src.scene import SceneGraph
from src.world_model import GNNWorldModel
from src.rendering import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    def test_pipeline(self):
        # 1. Scene Graph
        scene = SceneGraph()
        scene.add_object("obj1", {"position": [0, 0, 0], "velocity": [1, 0, 0], "color": [1, 0, 0]})
        scene.add_object("obj2", {"position": [2, 0, 0], "velocity": [-1, 0, 0], "color": [0, 0, 1]})
        scene.add_relation("obj1", "obj2", "proximity", {"weight": 0.5})

        data = scene.to_torch_geometric()
        self.assertEqual(data.x.shape[0], 2)
        # Check edge index shape.
        self.assertEqual(data.edge_index.shape[1], 1)

        # 2. World Model
        # Input dim 15, hidden 16, output 15
        model = GNNWorldModel(input_dim=15, hidden_dim=16, output_dim=15, num_experts=2, k=1)

        # Clone old x to verify update
        old_x = data.x.clone()

        next_state = model.step(data)

        self.assertEqual(next_state.x.shape, old_x.shape)
        # Check that state has changed
        self.assertFalse(torch.allclose(old_x, next_state.x))

        # 3. Renderer
        # Mock pipelines to avoid download
        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline') as mock_sd, \
             patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline') as mock_video:

            # Setup mocks
            mock_pipe_instance = MagicMock()
            mock_sd.from_pretrained.return_value = mock_pipe_instance
            mock_pipe_instance.to.return_value = mock_pipe_instance # Handle .to(device)
            # Mock output of SD pipeline
            mock_image = MagicMock()
            mock_pipe_instance.return_value.images = [mock_image]

            mock_video_instance = MagicMock()
            mock_video.from_pretrained.return_value = mock_video_instance
            mock_video_instance.to.return_value = mock_video_instance
            # Mock output of Video pipeline
            # TextToVideoSDPipeline output object usually has 'frames' attribute
            mock_frames = [MagicMock()]
            mock_video_output = MagicMock()
            mock_video_output.frames = mock_frames
            mock_video_instance.return_value = mock_video_output

            renderer = DiffusersRenderer(device='cpu')

            # Render Image
            # Ensure it tries to load pipeline
            img = renderer.render_image(next_state, "A test scene")

            # Verify pipeline was called
            mock_sd.from_pretrained.assert_called()
            mock_pipe_instance.assert_called()
            self.assertEqual(img, mock_image)

            # Render Video
            # Create a mock trajectory with cloned states to simulate movement
            trajectory = [next_state]
            vid = renderer.render_video(trajectory, "A test video")

            # Verify video pipeline called
            mock_video.from_pretrained.assert_called()
            mock_video_instance.assert_called()
            self.assertEqual(vid, mock_frames[0])

if __name__ == '__main__':
    unittest.main()
