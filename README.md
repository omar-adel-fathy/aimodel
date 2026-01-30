# Turbo-Charged World Model

This project implements a high-performance generative world model by stacking best-in-class open-source components. It combines a Graph Neural Network (GNN) based physics engine with state-of-the-art text-to-image and text-to-video models for rendering.

## Core Architecture

The system is built on five key pillars:

1.  **Text → Image / Style Backbone**: Uses models like Stable Diffusion / SDXL as a pixel decoder, conditioned on the world state.
2.  **Video Generation Layer**: Leveraging models like Open-Sora or CogVideoX for cinematic motion, guided by scene trajectories.
3.  **3D Scene / Graph Tools**: utilizing Open3D and NetworkX to build a Neural-3D graph.
4.  **World-Model & Physics**: A GNN-based physics engine (using PyTorch Geometric) inspired by "Graph Networks as Learnable Physics Engines".
5.  **Scaling & Efficiency**: Implementing Mixture-of-Experts (MoE) for efficient dynamics decoding.

## Getting Started

### Prerequisites

Install dependencies:
```bash
pip install -r requirements.txt
```

### Usage

1. **Scene Graph**: Create and populate a scene graph.
2. **World Model**: Initialize the GNN-based physics engine.
3. **Renderer**: Use the Diffusers-based renderer for visualization.

```python
from src.scene import SceneGraph
from src.world_model import GNNWorldModel
from src.rendering import DiffusersRenderer

# Initialize Scene
scene = SceneGraph()
scene.add_object("obj1", {"position": [0, 0, 0], "color": [1, 0, 0]})

# Run Physics
model = GNNWorldModel()
state = scene.to_torch_geometric()
next_state = model.step(state)

# Render
renderer = DiffusersRenderer()
image = renderer.render_image(next_state, "A futuristic scene")
image.save("output.png")
```

### Testing

Run integration tests:
```bash
PYTHONPATH=. python3 tests/test_integration.py
```
