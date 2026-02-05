import unittest
import torch
import numpy as np
from src.scene.graph import SceneGraph

class TestSceneGraph(unittest.TestCase):
    def test_add_object_and_conversion(self):
        sg = SceneGraph()
        sg.add_object("obj1", {
            "pos": [1.0, 2.0, 3.0],
            "vel": [0.1, 0.2, 0.3],
            "radius": 0.5,
            "mass": 2.0,
            "color": [1.0, 0.0, 0.0]
        })

        data = sg.to_torch_geometric()
        self.assertEqual(data.x.shape, (1, 15))
        # Check pos
        self.assertTrue(torch.allclose(data.x[0, 0:3], torch.tensor([1.0, 2.0, 3.0])))
        # Check vel
        self.assertTrue(torch.allclose(data.x[0, 3:6], torch.tensor([0.1, 0.2, 0.3])))
        # Check mass (index 7)
        self.assertTrue(torch.allclose(data.x[0, 7], torch.tensor([2.0])))

    def test_add_relation(self):
        sg = SceneGraph()
        sg.add_object("obj1", {})
        sg.add_object("obj2", {})
        sg.add_relation("obj1", "obj2", "collision", {"weight": 0.5})

        data = sg.to_torch_geometric()
        self.assertEqual(data.edge_index.shape, (2, 1))
        self.assertEqual(data.edge_attr.shape, (1, 2))

        # Check relation type (collision=0) and weight
        self.assertEqual(data.edge_attr[0, 0].item(), 0.0)
        self.assertEqual(data.edge_attr[0, 1].item(), 0.5)

    def test_empty_graph(self):
        sg = SceneGraph()
        data = sg.to_torch_geometric()
        self.assertEqual(data.x.shape, (0, 15))
        self.assertEqual(data.edge_index.shape, (2, 0))

if __name__ == '__main__':
    unittest.main()
