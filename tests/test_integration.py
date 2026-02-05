import unittest
from unittest.mock import MagicMock, patch
import torch
from src.scene.graph import SceneGraph
from src.world_model.gnn_model import GNNWorldModel
from src.rendering.diffusers_renderer import DiffusersRenderer

class TestIntegration(unittest.TestCase):
    @patch('src.rendering.diffusers_renderer.StableDiffusionPipeline')
    @patch('src.rendering.diffusers_renderer.TextToVideoSDPipeline')
    def test_full_pipeline(self, mock_video_pipe, mock_image_pipe):
        # 1. Setup Scene
        scene = SceneGraph()
        scene.add_object("obj1", {"pos": [0.0, 0.0, 0.0], "color": [1.0, 0.0, 0.0]})
        scene.add_object("obj2", {"pos": [1.0, 0.0, 0.0], "color": [0.0, 1.0, 0.0]})
        scene.add_relation("obj1", "obj2", "collision")

        # Convert to initial state
        state = scene.to_torch_geometric()

        # 2. Setup World Model
        world_model = GNNWorldModel(node_input_dim=15, output_dim=15)

        # 3. Step Physics
        next_state = world_model.step(state)

        self.assertNotEqual(id(state), id(next_state))
        self.assertEqual(next_state.x.shape, state.x.shape)

        # 4. Render Image
        # Setup mocks
        mock_pipeline_instance = MagicMock()
        mock_image_pipe.from_pretrained.return_value = mock_pipeline_instance
        mock_pipeline_instance.to.return_value = mock_pipeline_instance
        mock_pipeline_instance.return_value.images = ["mock_image"]

        renderer = DiffusersRenderer(device='cpu')
        image = renderer.render_image(next_state, "A scene with two objects")

        self.assertEqual(image, "mock_image")

        # 5. Render Video (trajectory)
        # Setup mocks
        mock_video_instance = MagicMock()
        mock_video_pipe.from_pretrained.return_value = mock_video_instance
        mock_video_instance.to.return_value = mock_video_instance
        mock_video_instance.return_value.frames = ["frame1", "frame2"]

        trajectory = [state, next_state]
        frames = renderer.render_video(trajectory, "A video of moving objects")

        self.assertEqual(frames, ["frame1", "frame2"])

if __name__ == '__main__':
    unittest.main()
