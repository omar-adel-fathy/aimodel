import unittest
import torch
import shutil
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    def test_full_pipeline(self):
        # 1. Setup Scene
        print("\n--- Setting up Scene ---")
        scene = SceneGraph()

        # Add a couple of objects
        scene.add_object('obj1', {
            'position': [0.0, 0.0, 0.0],
            'velocity': [0.1, 0.0, 0.0],
            'color': [1.0, 0.0, 0.0]
        })
        scene.add_object('obj2', {
            'position': [1.0, 1.0, 1.0],
            'velocity': [-0.1, 0.0, 0.0],
            'color': [0.0, 0.0, 1.0]
        })

        # Add relation
        scene.add_relation('obj1', 'obj2', relation_type=1, weight=0.8)

        # Convert to PyG Data
        data = scene.to_torch_geometric()
        self.assertEqual(data.x.shape[0], 2) # 2 nodes
        self.assertEqual(data.edge_index.shape[1], 1) # 1 edge

        # 2. Initialize World Model
        print("--- Initializing World Model ---")
        # 15 input features (pos, vel, etc.), 2 edge features
        model = GNNWorldModel(node_in_dim=15, edge_in_dim=2, hidden_dim=16, num_experts=2)

        # 3. Simulate Steps
        print("--- Simulating Physics ---")
        trajectory = []
        current_state = data
        trajectory.append(current_state)

        for _ in range(3):
            next_state = model.step(current_state)
            self.assertEqual(next_state.x.shape, current_state.x.shape)
            trajectory.append(next_state)
            current_state = next_state

        self.assertEqual(len(trajectory), 4)

        # 4. Render
        print("--- Rendering ---")
        renderer = DiffusersRenderer()

        # Test Image Render (Mocked)
        img_out = renderer.render_image(trajectory[-1], "A futuristic scene with floating orbs", mock=True)
        self.assertEqual(img_out, "mock_image_output")

        # Test Video Render (Mocked)
        vid_out = renderer.render_video(trajectory, "A video of floating orbs moving", mock=True)
        self.assertEqual(vid_out, "mock_video_output")

        print("Integration Test Passed!")

if __name__ == '__main__':
    unittest.main()
