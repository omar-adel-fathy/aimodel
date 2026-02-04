import unittest
from unittest.mock import MagicMock, patch
import torch
import numpy as np
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer
import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

class TestIntegration(unittest.TestCase):
    def setUp(self):
        # Create a scene
        self.scene = SceneGraph()
        self.scene.add_object('obj1', {'position': [1.0, 0.0, 0.0], 'color': [1.0, 0.0, 0.0]})
        self.scene.add_object('obj2', {'position': [-1.0, 0.0, 0.0], 'color': [0.0, 0.0, 1.0]})
        self.scene.add_relation('obj1', 'obj2', 'proximity')

    def test_full_pipeline(self):
        # 1. Convert to GNN input
        data = self.scene.to_torch_geometric()
        self.assertEqual(data.x.shape, (2, 15))
        self.assertEqual(data.edge_index.shape, (2, 1))

        # 2. Initialize World Model
        world_model = GNNWorldModel(input_dim=15, hidden_dim=16, output_dim=15)

        # 3. Step physics
        next_state = world_model.step(data)
        self.assertEqual(next_state.x.shape, (2, 15))
        # Note: Depending on initialization, next_state might be very close to data if delta is small
        # But random init usually gives some delta.

        # 4. Rendering
        # Mock diffusers to avoid loading heavy models
        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline') as MockSD, \
             patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline') as MockVideo:

            # Setup mock return values for Image Pipeline
            mock_img_pipe = MagicMock()
            mock_img_pipe.to.return_value = mock_img_pipe # Mock .to() returning self

            mock_image = MagicMock()
            mock_img_pipe.return_value.images = [mock_image]
            MockSD.from_pretrained.return_value = mock_img_pipe

            # Setup mock return values for Video Pipeline
            mock_video_pipe = MagicMock()
            mock_video_pipe.to.return_value = mock_video_pipe

            mock_video_output = MagicMock()
            mock_video_output.frames = [[mock_image] * 5] # Batch of videos, returns list of frames
            mock_video_pipe.return_value = mock_video_output

            MockVideo.from_pretrained.return_value = mock_video_pipe

            renderer = DiffusersRenderer(device='cpu')

            # Render Image
            img = renderer.render_image(next_state, "A futuristic scene")
            self.assertEqual(img, mock_image)

            # Render Video
            trajectory = [data, next_state]
            vid = renderer.render_video(trajectory, "A cinematic shot")
            self.assertEqual(len(vid), 5)
            self.assertEqual(vid[0], mock_image)

    def test_renderer_fallback(self):
        # Test fallback when diffusers fails to load
        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline') as MockSD:
             MockSD.from_pretrained.side_effect = OSError("Model not found")

             renderer = DiffusersRenderer(device='cpu')
             data = self.scene.to_torch_geometric()

             # Should return a PIL image from schematic renderer
             img = renderer.render_image(data, "prompt")
             self.assertTrue(hasattr(img, 'size'))
             self.assertEqual(img.size, (512, 512))

if __name__ == '__main__':
    unittest.main()
