import unittest
from unittest.mock import MagicMock, patch
import torch
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):

    def setUp(self):
        # 1. Setup Scene
        self.sg = SceneGraph()
        self.sg.add_object("obj1", {"position": [0, 0, 0], "velocity": [1, 0, 0], "radius": 0.5, "mass": 1.0})
        self.sg.add_object("obj2", {"position": [1, 1, 1], "velocity": [0, 1, 0], "radius": 0.5, "mass": 1.0})
        self.sg.add_relation("obj1", "obj2", "collision", {"weight": 0.5})

        # 2. Setup World Model
        self.wm = GNNWorldModel(input_dim=15, hidden_dim=32, output_dim=15)

        # 3. Setup Renderer (with mocks to avoid loading large models)
        self.renderer = DiffusersRenderer(device="cpu")
        self.renderer._load_image_pipeline = MagicMock()
        self.renderer.image_pipe = MagicMock()
        self.renderer.image_pipe.return_value.images = [MagicMock()] # Mock output image

    def test_full_pipeline_step(self):
        print("\n--- Starting Integration Test ---")

        # Step 1: Scene to Graph Data
        state = self.sg.to_torch_geometric()
        print(f"State encoded. Nodes: {state.x.shape}")
        self.assertEqual(state.x.shape, (2, 15))

        # Step 2: World Model Dynamics
        next_state = self.wm.step(state)
        print(f"Dynamics step complete. Next state nodes: {next_state.x.shape}")
        self.assertEqual(next_state.x.shape, (2, 15))

        # Step 3: Rendering
        # Mocking the rendering output
        image = self.renderer.render_image(next_state, "A photo of objects colliding")
        print("Render image called.")

        self.assertIsNotNone(image)
        print("Integration test passed!")

if __name__ == "__main__":
    unittest.main()
