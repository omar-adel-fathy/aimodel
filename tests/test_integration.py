import unittest
from unittest.mock import MagicMock, patch
import torch
import shutil
import os
import sys

# Ensure src is in path
sys.path.append(os.getcwd())

from src.scene import SceneGraph
from src.world_model import GNNWorldModel
from src.rendering import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    def setUp(self):
        # Create a simple scene
        self.scene = SceneGraph()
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
        self.scene.add_relation('obj1', 'obj2', 'interactions', {'weight': 1.0})

    def test_gnn_world_model_step(self):
        model = GNNWorldModel(input_dim=15, hidden_dim=16, num_experts=2, k=1)

        # Run step
        next_state = model.step(self.scene)

        # Verify state updated (positions should change due to predicted delta)
        # Note: Initial weights are random, so delta might be small or random.
        # But we check that it runs without error and returns a SceneGraph.
        self.assertIsInstance(next_state, SceneGraph)

        # Check if values are floats
        pos = next_state.graph.nodes['obj1']['position']
        self.assertEqual(len(pos), 3)
        self.assertIsInstance(pos[0], float)

    @patch('diffusers.StableDiffusionPipeline')
    def test_renderer_image(self, mock_pipeline_cls):
        # Mock the pipeline
        mock_pipeline = MagicMock()
        mock_pipeline_cls.from_pretrained.return_value = mock_pipeline
        # Handle .to(device) call
        mock_pipeline.to.return_value = mock_pipeline

        mock_image = MagicMock()
        mock_pipeline.return_value.images = [mock_image]

        renderer = DiffusersRenderer()
        img = renderer.render_image(self.scene, "A test scene")

        self.assertEqual(img, mock_image)
        mock_pipeline.assert_called()

    @patch('diffusers.TextToVideoSDPipeline')
    def test_renderer_video(self, mock_pipeline_cls):
        # Mock
        mock_pipeline = MagicMock()
        mock_pipeline_cls.from_pretrained.return_value = mock_pipeline
        # Handle .to(device) call
        mock_pipeline.to.return_value = mock_pipeline

        mock_frames = [MagicMock(), MagicMock()]
        mock_output = MagicMock()
        mock_output.frames = [mock_frames] # Batch of frames
        mock_pipeline.return_value = mock_output

        renderer = DiffusersRenderer()
        trajectory = [self.scene, self.scene]
        video = renderer.render_video(trajectory, "A test video")

        self.assertEqual(video, mock_frames)

    def test_renderer_fallback(self):
        # Force fail load
        with patch('diffusers.StableDiffusionPipeline') as mock_pipeline:
            mock_pipeline.from_pretrained.side_effect = OSError("Network error")

            renderer = DiffusersRenderer()
            img = renderer.render_image(self.scene, "A test scene")

            # Should return PIL Image (schematic)
            from PIL import Image
            self.assertIsInstance(img, Image.Image)
            # Verify it's not a MagicMock (unless Image is mocked, which it isn't here)
            self.assertEqual(img.size, (512, 512))

if __name__ == '__main__':
    unittest.main()
