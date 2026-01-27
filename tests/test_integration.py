import unittest
from unittest.mock import MagicMock, patch
import torch
import sys
import os

# Add root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.scene import SceneGraph
from src.world_model import GNNWorldModel
from src.rendering import DiffusersRenderer
from torch_geometric.data import Data

class TestIntegration(unittest.TestCase):
    def setUp(self):
        # Create a scene graph
        self.scene = SceneGraph()
        self.scene.add_object("obj1", {"pos": [0.0, 0.0, 0.0], "color": [1.0, 0.0, 0.0]})
        self.scene.add_object("obj2", {"pos": [1.0, 1.0, 0.0], "color": [0.0, 0.0, 1.0]})
        self.scene.add_relation("obj1", "obj2", "interaction")

        # Initialize models
        # Use small dims for speed
        self.world_model = GNNWorldModel(input_dim=15, hidden_dim=16, output_dim=15, num_experts=2)
        self.renderer = DiffusersRenderer()

    def test_pipeline(self):
        # 1. Convert scene to PyTorch Geometric Data
        initial_state = self.scene.to_torch_geometric()
        self.assertEqual(initial_state.x.shape, (2, 15))

        # 2. Simulate dynamics
        # We need to manually handle state copying to preserve trajectory
        trajectory = []

        # Deep copy for first frame
        current_data = Data(
            x=initial_state.x.clone(),
            edge_index=initial_state.edge_index.clone(),
            edge_attr=initial_state.edge_attr.clone()
        )
        trajectory.append(current_data)

        for _ in range(5):
            # Create next state container
            next_data = Data(
                x=current_data.x.clone(),
                edge_index=current_data.edge_index.clone(),
                edge_attr=current_data.edge_attr.clone()
            )

            # Step updates next_data.x
            self.world_model.step(next_data)

            trajectory.append(next_data)
            current_data = next_data

        self.assertEqual(len(trajectory), 6)

        # Check that states actually changed (unless model initialized to zero output)
        # GNNWorldModel has random init, so it should produce non-zero delta usually.
        # But let's check.
        self.assertFalse(torch.equal(trajectory[0].x, trajectory[-1].x), "State should evolve")

        # 3. Render
        # Mock the pipeline
        self.renderer.video_pipeline = MagicMock()
        # Mock the output of the pipeline
        mock_output = MagicMock()
        mock_output.frames = [[MagicMock()] * len(trajectory)] # One batch, list of frames
        self.renderer.video_pipeline.return_value = mock_output

        video = self.renderer.render_video(trajectory, "Simulation of balls")
        self.assertTrue(len(video) > 0)

        # 4. Render Layout Video (Fallback/Debug)
        layout_video = self.renderer.render_video(trajectory, "Simulation", export_layout_video=True)
        self.assertEqual(len(layout_video), 6)
        self.assertTrue(hasattr(layout_video[0], 'size')) # Check if it's an image

if __name__ == '__main__':
    unittest.main()
