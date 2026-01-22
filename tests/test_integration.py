import unittest
import torch
import networkx as nx
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer
from unittest.mock import MagicMock, patch

class TestIntegration(unittest.TestCase):
    def setUp(self):
        # Create a simple scene
        self.scene = SceneGraph()

        # Add objects (sphere, cube)
        self.scene.add_object("obj1", {
            "pos": [0.0, 0.0, 0.0],
            "vel": [0.1, 0.0, 0.0],
            "radius": 1.0,
            "mass": 10.0,
            "orientation": [1.0, 0.0, 0.0, 0.0],
            "color": [1.0, 0.0, 0.0]
        })

        self.scene.add_object("obj2", {
            "pos": [2.0, 0.0, 0.0],
            "vel": [-0.1, 0.0, 0.0],
            "radius": 1.0,
            "mass": 10.0,
            "orientation": [1.0, 0.0, 0.0, 0.0],
            "color": [0.0, 0.0, 1.0]
        })

        # Add relation
        self.scene.add_relation("obj1", "obj2", "collision_candidate", {"weight": 1.0})

    def test_full_pipeline(self):
        # 1. Convert Scene to Data
        data = self.scene.to_torch_geometric()
        self.assertIsNotNone(data.x)
        self.assertEqual(data.x.shape[0], 2) # 2 nodes
        self.assertEqual(data.x.shape[1], 15) # 15 features

        # 2. Initialize World Model
        # input_dim=15, hidden=16, experts=2
        model = GNNWorldModel(input_dim=15, hidden_dim=16, num_experts=2, k=1)

        # 3. Run Simulation Step
        next_state = model.step(data)

        # Check shapes
        self.assertEqual(next_state.x.shape, data.x.shape)
        # Check that state actually changed (unless model initialized to zero, but weights are random)
        self.assertFalse(torch.allclose(next_state.x, data.x))

        # 4. Render
        # Mocking the pipeline to avoid downloading models
        with patch('src.rendering.diffusers_renderer.StableDiffusionPipeline') as MockPipeline:
            renderer = DiffusersRenderer(device="cpu")

            # Mock the pipeline call
            mock_pipe_instance = MockPipeline.from_pretrained.return_value
            mock_pipe_instance.return_value.images = [torch.rand(3, 512, 512)]

            # Since we handle ImportError and OSError in Renderer, we might be in mock mode already if deps are missing.
            # But here we force it or test the logic.

            # If DiffusersRenderer failed to load real model (likely), it is in mock mode.
            img = renderer.render_image(next_state, "A photo of two spheres colliding")
            self.assertIsNotNone(img)

            # Test video render
            traj = [data, next_state]
            vid = renderer.render_video(traj, "Video of collision", export_layout_video=False)
            self.assertEqual(len(vid), 2)

if __name__ == '__main__':
    unittest.main()
