import unittest
import torch
import os
import sys

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
# We mock the renderer to avoid downloading huge models during CI/Test
from unittest.mock import MagicMock, patch

class TestIntegration(unittest.TestCase):
    def test_full_pipeline(self):
        print("Starting Full Pipeline Integration Test...")

        # 1. Setup Scene
        scene = SceneGraph()
        scene.add_object("obj1", {'pos': [0.0, 0.0, 0.0], 'vel': [1.0, 0.0, 0.0]})
        scene.add_object("obj2", {'pos': [1.0, 1.0, 1.0], 'vel': [-1.0, 0.0, 0.0]})
        scene.add_relation("obj1", "obj2", "collision", {'weight': 0.5})

        # Verify Scene -> Torch Geometric
        data = scene.to_torch_geometric()
        self.assertEqual(data.x.shape, (2, 15)) # 2 nodes, 15 features
        self.assertEqual(data.edge_index.shape, (2, 1)) # 1 edge
        self.assertEqual(data.edge_attr.shape, (1, 2)) # 1 edge, 2 features (type, weight)
        print("Scene Graph -> PyG Data: OK")

        # 2. Initialize World Model
        # Input dim 15, hidden 16, experts 2, top-k 1
        model = GNNWorldModel(node_dim=15, hidden_dim=16, num_experts=2, k=1)

        # 3. Step Physics
        new_state = model.step(data)

        # Verify output
        self.assertEqual(new_state.x.shape, (2, 15))
        self.assertNotEqual(new_state.x[0, 0].item(), data.x[0, 0].item()) # Position should have changed (likely, unless model initialized to exactly 0)
        print("World Model Step: OK")

        # 4. Mock Rendering (Image)
        # We don't want to actually load SD here, just verify the interface calls
        # We patch 'diffusers.StableDiffusionPipeline' because it's imported from there inside the method.
        # We also need to ensure diffusers is imported for patch to find it.
        import diffusers
        with patch('diffusers.StableDiffusionPipeline') as mock_sd:
            from src.rendering.diffusers_renderer import DiffusersRenderer

            # Setup mock return
            mock_pipe = MagicMock()
            mock_image = MagicMock()
            mock_pipe.return_value.images = [mock_image]
            mock_sd.from_pretrained.return_value = mock_pipe

            renderer = DiffusersRenderer(device="cpu")
            img = renderer.render_image(new_state, "A red ball colliding with a blue cube")

            self.assertEqual(img, mock_image)
            mock_sd.from_pretrained.assert_called()
            print("Renderer (Image) Interface: OK")

        # 4b. Test Layout Generation (Conditioning)
        renderer = DiffusersRenderer(device="cpu")
        layout = renderer._render_layout(new_state)
        self.assertIsNotNone(layout)
        self.assertEqual(layout.size, (512, 512))
        print("Renderer Layout Generation: OK")

        # 5. Mock Rendering (Video)
        with patch('diffusers.DiffusionPipeline') as mock_video_cls:
             # Setup mock return
            mock_pipe = MagicMock()
            mock_frames = MagicMock()
            mock_pipe.return_value.frames = [mock_frames]
            mock_video_cls.from_pretrained.return_value = mock_pipe

            video = renderer.render_video([new_state], "A video of a ball moving")

            self.assertEqual(video, mock_frames)
            mock_video_cls.from_pretrained.assert_called()
            print("Renderer (Video) Interface: OK")

        # 5b. Test Video Layout Generation (Schematic)
        layout_frames = renderer.render_video([new_state, new_state], "prompt", export_layout_video=True)
        self.assertEqual(len(layout_frames), 2)
        self.assertEqual(layout_frames[0].size, (512, 512))
        print("Renderer (Video) Schematic: OK")

        print("Integration Test Complete.")

if __name__ == '__main__':
    unittest.main()
