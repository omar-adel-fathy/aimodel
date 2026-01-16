import unittest
import numpy as np
import torch
from src.scene.graph import SceneGraph

class TestSceneGraph(unittest.TestCase):
    def test_add_object_and_conversion(self):
        scene = SceneGraph()

        # Add two objects
        # 15 dims: 3 pos, 3 vel, 1 rad, 1 mass, 4 ori, 3 color
        obj1 = scene.add_object(
            pos=[0, 0, 0], vel=[1, 0, 0], radius=1.0, mass=1.0,
            orientation=[0, 0, 0, 1], color=[1, 0, 0]
        )
        obj2 = scene.add_object(
            pos=[10, 0, 0], vel=[-1, 0, 0], radius=1.0, mass=1.0,
            orientation=[0, 0, 0, 1], color=[0, 0, 1]
        )

        scene.add_relation(obj1, obj2, relation_type=1, weight=0.5)

        data = scene.to_geometric_data()

        self.assertEqual(data.x.shape, (2, 15))
        self.assertEqual(data.edge_index.shape, (2, 1))
        self.assertEqual(data.edge_attr.shape, (1, 2)) # [type, weight]

        # Check values
        self.assertTrue(torch.allclose(data.x[0, :3], torch.tensor([0., 0., 0.])))
        self.assertTrue(torch.allclose(data.x[1, :3], torch.tensor([10., 0., 0.])))

if __name__ == '__main__':
    unittest.main()
