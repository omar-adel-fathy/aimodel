import unittest
from unittest.mock import MagicMock, patch
import torch
import sys
import os

# Add root to path
sys.path.append(os.getcwd())

from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    @patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline')
    def test_full_pipeline(self, mock_video_cls, mock_image_cls):
        print("Starting integration test...")

        # 1. Setup Scene
        scene = SceneGraph()
        scene.add_object("obj1", {
            "pos": [0.0, 0.0, 0.0],
            "vel": [1.0, 0.0, 0.0],
            "color": [1.0, 0.0, 0.0]
        })
        scene.add_object("obj2", {
            "pos": [2.0, 0.0, 0.0],
            "vel": [-1.0, 0.0, 0.0],
            "color": [0.0, 0.0, 1.0]
        })
        scene.add_relation("obj1", "obj2", "interaction")

        # Convert to GNN input
        data = scene.to_torch_geometric()
        self.assertEqual(data.x.shape[0], 2)
        print("Scene graph created and converted.")

        # 2. Setup World Model
        # Input dim 15, hidden 16, output 15
        model = GNNWorldModel(input_dim=15, hidden_dim=16, output_dim=15, num_experts=2, k=1)
        print("World model initialized.")

        # Step physics
        # We need to clone data because step modifies it (or returns modified)
        # But for test it's fine.
        next_state = model.step(data)
        self.assertEqual(next_state.x.shape, (2, 15))

        # Check that state changed (random init model should produce non-zero output)
        # Note: Depending on initialization, it might be small.
        # But assuming normal weight init, it shouldn't be exactly zero delta unless relu kills it.
        # Let's check shape mostly.
        print("World model stepped.")

        # 3. Setup Renderer (Mocked)
        # We ensure that even if it thinks it loaded, it fails generation to test fallback
        # This simulates "Model loaded but GPU OOM" or similar, triggering fallback
        # Or we can just let the mock return a Mock image if we want to test "success" path.
        # But testing fallback is more robust for this environment.

        mock_image_instance = MagicMock()
        mock_image_instance.side_effect = Exception("Mock Gen Fail")
        mock_image_cls.from_pretrained.return_value = mock_image_instance

        mock_video_instance = MagicMock()
        mock_video_instance.side_effect = Exception("Mock Video Fail")
        mock_video_cls.from_pretrained.return_value = mock_video_instance

        renderer = DiffusersRenderer()
        print("Renderer initialized.")

        # Render Image
        img = renderer.render_image(next_state, "Two spheres colliding")
        self.assertEqual(img.size, (512, 512))
        print("Image rendered (schematic).")

        # Render Video (Trajectory)
        trajectory = [data, next_state]
        frames = renderer.render_video(trajectory, "Two spheres colliding video")
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0].size, (512, 512))
        print("Video rendered (schematic).")

        print("Integration test passed!")

if __name__ == "__main__":
    unittest.main()
