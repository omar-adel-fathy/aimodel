import unittest
from unittest.mock import MagicMock, patch
import torch
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer
from PIL import Image

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.sg = SceneGraph()
        self.world_model = GNNWorldModel(input_dim=15, hidden_dim=32, output_dim=15)
        self.renderer = DiffusersRenderer(device='cpu')

    @patch('diffusers.StableDiffusionPipeline')
    def test_full_loop(self, mock_pipeline_cls):
        # Mock renderer to avoid loading heavy models
        mock_pipeline = MagicMock()
        mock_pipeline.to.return_value = mock_pipeline
        mock_output = MagicMock()
        mock_output.images = [Image.new('RGB', (10, 10))]
        mock_pipeline.return_value = mock_output
        mock_pipeline_cls.from_pretrained.return_value = mock_pipeline

        # 1. Setup Scene
        self.sg.add_object("ball", {'position': [0, 0, 0], 'velocity': [1, 0, 0], 'color': [1, 0, 0]})
        self.sg.add_object("box", {'position': [2, 0, 0], 'velocity': [-1, 0, 0], 'color': [0, 1, 0]})
        self.sg.add_relation("ball", "box", "proximity")

        # 2. Convert to PyG
        state = self.sg.to_torch_geometric()
        self.assertEqual(state.x.shape[0], 2)

        # 3. Simulate Physics
        next_state = self.world_model.step(state)
        self.assertEqual(next_state.x.shape, state.x.shape)

        # 4. Render
        img = self.renderer.render_image(next_state, "A ball hitting a box")
        self.assertIsInstance(img, Image.Image)

if __name__ == '__main__':
    unittest.main()
