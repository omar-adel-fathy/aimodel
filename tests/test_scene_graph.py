import unittest
import torch
import networkx as nx
from src.scene.graph import SceneGraph

class TestSceneGraph(unittest.TestCase):
    def setUp(self):
        self.sg = SceneGraph()

    def test_add_object(self):
        self.sg.add_object("obj1", {'position': [0,0,0], 'velocity': [1,0,0], 'color': [1,0,0]})
        self.assertIn("obj1", self.sg.graph.nodes)
        self.assertEqual(self.sg.graph.nodes["obj1"]['position'], [0,0,0])

    def test_add_relation(self):
        self.sg.add_object("obj1", {})
        self.sg.add_object("obj2", {})
        self.sg.add_relation("obj1", "obj2", "collision")
        self.assertTrue(self.sg.graph.has_edge("obj1", "obj2"))
        self.assertEqual(self.sg.graph.edges["obj1", "obj2"]['relation_type'], 0)

    def test_to_torch_geometric(self):
        self.sg.add_object("obj1", {'position': [1,0,0], 'velocity': [0,1,0]})
        self.sg.add_object("obj2", {'position': [0,1,0], 'velocity': [0,0,1]})
        self.sg.add_relation("obj1", "obj2", "proximity")

        data = self.sg.to_torch_geometric()

        self.assertEqual(data.x.shape, (2, 15))
        self.assertEqual(data.edge_index.shape, (2, 1))
        self.assertEqual(data.edge_attr.shape, (1, 2))

        # Check specific values
        # obj1 pos is 1,0,0
        self.assertEqual(data.x[0, 0].item(), 1.0)

    def test_empty_graph(self):
        data = self.sg.to_torch_geometric()
        self.assertEqual(data.x.shape, (0, 15))
        self.assertEqual(data.edge_index.shape, (2, 0))

if __name__ == '__main__':
    unittest.main()
