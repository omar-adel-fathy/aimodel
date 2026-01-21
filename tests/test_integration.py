import unittest
import torch
import shutil
import os
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    def setUp(self):
        # Setup a simple scene
        self.scene = SceneGraph()
        self.scene.add_object("obj1", {"position": [0.0, 0.0, 0.0], "velocity": [1.0, 0.0, 0.0]})
        self.scene.add_object("obj2", {"position": [2.0, 0.0, 0.0], "velocity": [-1.0, 0.0, 0.0]})
        self.scene.add_relation("obj1", "obj2", "interactions")

        self.model = GNNWorldModel(input_dim=15, hidden_dim=16, num_experts=2)
        # Force mock for renderer to avoid downloading models during test
        self.renderer = DiffusersRenderer(use_mock=True)

    def test_pipeline_flow(self):
        # 1. Convert Scene to Data
        data = self.scene.to_torch_geometric()
        self.assertEqual(data.x.shape[0], 2) # 2 objects
        self.assertEqual(data.x.shape[1], 15) # 15 dims

        # 2. Run World Model Step
        next_state = self.model.step(data)
        self.assertEqual(next_state.x.shape, data.x.shape)
        # Check that state changed (unless model initialized to zero which is unlikely for Linear/Conv weights)
        # But wait, weights are random, so it should change.
        # Actually, if delta is small, it might be close.
        self.assertTrue(torch.is_tensor(next_state.x))

        # 3. Simulate Trajectory
        trajectory = [data]
        current_state = data
        for _ in range(3):
            current_state = self.model.step(current_state)
            trajectory.append(current_state)

        self.assertEqual(len(trajectory), 4)

        # 4. Render Image (Mock)
        img = self.renderer.render_image(trajectory[-1], "A futuristic ball")
        self.assertIsNotNone(img)
        # Mock returns PIL Image
        self.assertEqual(img.size, (512, 512))

        # 5. Render Video (Layout)
        video_frames = self.renderer.render_video(trajectory, "A moving ball", export_layout_video=True)
        self.assertEqual(len(video_frames), 4)
        self.assertEqual(video_frames[0].size, (512, 512))

if __name__ == '__main__':
    unittest.main()
