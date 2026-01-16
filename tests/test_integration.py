import unittest
from unittest.mock import MagicMock, patch
import torch
import numpy as np
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    def test_full_pipeline(self, mock_sd_pipeline):
        # 1. Setup Scene
        scene = SceneGraph()
        obj1 = scene.add_object(
            pos=[0, 0, 0], vel=[0.1, 0, 0], radius=1.0, mass=1.0,
            orientation=[0, 0, 0, 1], color=[1, 0, 0]
        )
        obj2 = scene.add_object(
            pos=[5, 0, 0], vel=[-0.1, 0, 0], radius=1.0, mass=1.0,
            orientation=[0, 0, 0, 1], color=[0, 0, 1]
        )
        scene.add_relation(obj1, obj2, relation_type=1, weight=1.0)

        # Convert to data
        data = scene.to_geometric_data()

        # 2. Setup World Model
        # Input dim 15 as defined in SceneGraph
        model = GNNWorldModel(input_dim=15, hidden_dim=32, num_experts=2, k=2)

        # 3. Step Physics
        # Encode
        latent_state = model.encode(data)

        # Step (Dynamics)
        delta_x = model.step(latent_state)

        # Apply update (Naively update positions in graph for next step)
        # In a real loop, we'd update data.x or the scene objects
        next_x = data.x + delta_x

        # Verify dynamics produced something
        self.assertEqual(delta_x.shape, (2, 15))
        self.assertNotEqual(delta_x.abs().sum(), 0) # Should have some update

        # 4. Render
        # Mocking the pipeline inside renderer
        mock_pipe_instance = MagicMock()
        mock_sd_pipeline.from_pretrained.return_value = mock_pipe_instance
        mock_pipe_instance.to.return_value = mock_pipe_instance
        mock_image = "mock_image_object"
        mock_pipe_instance.return_value.images = [mock_image]

        renderer = DiffusersRenderer(device="cpu")

        # Render the ORIGINAL state
        img = renderer.render_image(data, "A scene with objects")
        self.assertEqual(img, mock_image)

        # Create a new data object for next state and render
        data.x = next_x
        img_next = renderer.render_image(data, "A scene with objects after step")
        self.assertEqual(img_next, mock_image)

if __name__ == '__main__':
    unittest.main()
