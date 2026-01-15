import torch
import pytest
import networkx as nx
from src.scene.graph import SceneGraph

def test_scene_graph_add_object():
    sg = SceneGraph()
    sg.add_object("obj1", {"position": [1, 2, 3], "mass": 5.0})
    assert "obj1" in sg.graph.nodes
    assert sg.graph.nodes["obj1"]["mass"] == 5.0

def test_scene_graph_to_torch_geometric():
    sg = SceneGraph()
    # Add two objects
    sg.add_object("obj1", {
        "position": [0, 0, 0],
        "velocity": [1, 0, 0],
        "radius": 1.0,
        "mass": 10.0,
        "orientation": [1, 0, 0, 0],
        "color": [1, 0, 0]
    })
    sg.add_object("obj2", {
        "position": [10, 0, 0],
        "velocity": [-1, 0, 0],
        "radius": 1.0,
        "mass": 10.0,
        "orientation": [1, 0, 0, 0],
        "color": [0, 1, 0]
    })

    # Add relation
    sg.add_relation("obj1", "obj2", "collision")

    data = sg.to_torch_geometric()

    assert data.x.shape == (2, 15)
    assert data.edge_index.shape == (2, 1)

    # Check features of obj1 (index 0 usually if inserted first)
    # x: pos(3) vel(3) rad(1) mass(1) orient(4) color(3)
    # obj1: 0,0,0, 1,0,0, 1, 10, 1,0,0,0, 1,0,0
    expected_obj1 = torch.tensor([0.,0.,0., 1.,0.,0., 1., 10., 1.,0.,0.,0., 1.,0.,0.])

    # We can't guarantee order unless we check node_id map, but implementation iterates list(graph.nodes)
    # which usually preserves insertion order in Python 3.7+

    # Let's just check one of them matches expected
    assert torch.allclose(data.x[0], expected_obj1) or torch.allclose(data.x[1], expected_obj1)

def test_scene_graph_empty():
    sg = SceneGraph()
    data = sg.to_torch_geometric()
    assert data.x.shape == (0, 15)
    assert data.edge_index.shape == (2, 0)
