import unittest
import torch
import shutil
import os
from unittest.mock import MagicMock, patch
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.scene = SceneGraph()
        self.world_model = GNNWorldModel(node_dim=15, edge_dim=2)
        self.renderer = DiffusersRenderer()

    def test_full_pipeline(self):
        # 1. Setup Scene
        self.scene.add_object('obj1', {
            'position': [0.0, 0.0, 0.0],
            'velocity': [1.0, 0.0, 0.0],
            'color': [1.0, 0.0, 0.0]
        })
        self.scene.add_object('obj2', {
            'position': [2.0, 0.0, 0.0],
            'velocity': [-1.0, 0.0, 0.0],
            'color': [0.0, 0.0, 1.0]
        })
        self.scene.add_relation('obj1', 'obj2', 'proximity', {'weight': 0.5})

        data = self.scene.to_torch_geometric()
        self.assertEqual(data.x.shape, (2, 15))
        self.assertEqual(data.edge_index.shape, (2, 1))

        # 2. Run World Model
        next_state = self.world_model.step(data)
        self.assertEqual(next_state.x.shape, (2, 15))

        # 3. Render
        # Mocking diffusers to avoid loading models
        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline') as mock_sd:
            mock_pipeline = MagicMock()
            mock_pipeline.to.return_value = mock_pipeline # Handle .to(device)
            # Mock the __call__ return value
            mock_pipeline.return_value.images = [MagicMock()]
            mock_sd.from_pretrained.return_value = mock_pipeline

            # Since we imported DIFFUSERS_AVAILABLE, we need to ensure it's True for this test to try loading
            with patch('src.rendering.diffusers_renderer.DIFFUSERS_AVAILABLE', True):
                img = self.renderer.render_image(next_state, "A test scene")
                self.assertIsNotNone(img)

        # Test Video Rendering fallback (schematic) or mocked
        trajectory = [data, next_state]
        with patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline') as mock_video:
             mock_pipeline = MagicMock()
             mock_pipeline.to.return_value = mock_pipeline
             mock_pipeline.return_value.frames = [MagicMock(), MagicMock()]
             mock_video.from_pretrained.return_value = mock_pipeline

             with patch('src.rendering.diffusers_renderer.DIFFUSERS_AVAILABLE', True):
                 video = self.renderer.render_video(trajectory, "A moving scene")
                 self.assertEqual(len(video), 2)

if __name__ == '__main__':
    unittest.main()
