import unittest
from unittest.mock import MagicMock, patch
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    def test_pipeline(self):
        # 1. Setup Scene
        scene = SceneGraph()
        scene.add_object('obj1', {'pos': [0.0, 0.0, 0.0], 'color': [1.0, 0.0, 0.0], 'radius': 0.5})
        scene.add_object('obj2', {'pos': [1.0, 1.0, 0.0], 'color': [0.0, 1.0, 0.0], 'radius': 0.5})
        scene.add_relation('obj1', 'obj2', 'proximity')

        data = scene.to_torch_geometric()
        self.assertEqual(data.x.shape, (2, 15))
        self.assertEqual(data.edge_index.shape, (2, 1))

        # 2. Run World Model
        model = GNNWorldModel(input_dim=15, hidden_dim=16, num_experts=2)
        next_state = model.step(data)
        self.assertEqual(next_state.shape, (2, 15))

        # Update state (manually for test)
        data.x = next_state

        # 3. Render
        # Mock diffusers to avoid loading models
        # We need to patch where it is imported in the module
        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline') as MockImgPipe, \
             patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline') as MockVidPipe:

            # Setup mocks
            mock_img_pipe_instance = MagicMock()
            mock_img_pipe_instance.to.return_value = mock_img_pipe_instance
            MockImgPipe.from_pretrained.return_value = mock_img_pipe_instance
            mock_img_pipe_instance.return_value.images = [MagicMock()] # Dummy image

            mock_vid_pipe_instance = MagicMock()
            mock_vid_pipe_instance.to.return_value = mock_vid_pipe_instance
            MockVidPipe.from_pretrained.return_value = mock_vid_pipe_instance
            mock_vid_pipe_instance.return_value.frames = [MagicMock()] # Dummy frames

            renderer = DiffusersRenderer(device='cpu')

            # Test Render Image
            img = renderer.render_image(data, "A scene")
            self.assertIsNotNone(img)

            # Test Render Video
            traj = [data, data] # Dummy trajectory
            vid = renderer.render_video(traj, "A video")
            self.assertIsNotNone(vid)

if __name__ == '__main__':
    unittest.main()
