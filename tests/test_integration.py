import unittest
import torch
import sys
import os
from unittest.mock import MagicMock

# Mock diffusers to avoid heavy download/import during tests
# This simulates an environment where diffusers is either not installed
# or we simply don't want to load the models.
sys.modules["diffusers"] = MagicMock()
# Ensure the mock raises ImportError if we want to test the fallback explicitly,
# OR let it pass and fail at runtime.
# Better: Just let the renderer fail to load the pipeline or fallback.
# Actually, the renderer checks `ImportError`.
# If we set sys.modules['diffusers'] to None, it raises ModuleNotFoundError.
sys.modules["diffusers"] = None

# Add project root to path
sys.path.append(os.getcwd())

from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    def test_pipeline(self):
        print("Testing Integration Pipeline...")

        # 1. Create Scene
        scene = SceneGraph()

        # Object 1: Red sphere at (0,0,0) moving right
        scene.add_object("obj1", {
            "position": [0.0, 0.0, 0.0],
            "velocity": [1.0, 0.0, 0.0],
            "radius": 0.5,
            "mass": 1.0,
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "color": [1.0, 0.0, 0.0]
        })

        # Object 2: Blue sphere at (2,0,0) stationary
        scene.add_object("obj2", {
            "position": [2.0, 0.0, 0.0],
            "velocity": [0.0, 0.0, 0.0],
            "radius": 0.5,
            "mass": 1.0,
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "color": [0.0, 0.0, 1.0]
        })

        # Relation
        scene.add_relation("obj1", "obj2", "visual")

        # Convert to Data
        data = scene.to_torch_geometric()
        print(f"Graph Data: Nodes={data.x.shape[0]}, Features={data.x.shape[1]}")
        self.assertEqual(data.x.shape[0], 2)
        self.assertEqual(data.x.shape[1], 15) # 15 features

        # 2. Initialize World Model
        model = GNNWorldModel(input_dim=15, hidden_dim=32, output_dim=15)
        print("World Model initialized.")

        # 3. Simulate step
        next_state = model.step(data)
        self.assertEqual(next_state.x.shape, data.x.shape)
        print("World Model step successful.")

        # 4. Render
        # Force cpu if cuda not available to avoid errors in test env
        device = "cuda" if torch.cuda.is_available() else "cpu"
        renderer = DiffusersRenderer(device=device)
        print("Renderer initialized.")

        # Render Schematic Image
        img = renderer.render_image(next_state, "A scene with spheres")
        self.assertIsNotNone(img)
        self.assertEqual(img.size, (512, 512))
        print("Image rendering successful.")

        # Render Schematic Video (Trajectory)
        trajectory = [data, next_state]
        frames = renderer.render_video(trajectory, "A video of spheres", export_layout_video=True)
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0].size, (512, 512))
        print("Video rendering successful.")

        print("Integration test passed!")

if __name__ == '__main__':
    unittest.main()
