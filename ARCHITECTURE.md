# Architecture Design

## 1. Text → Image / Style Backbone
*   **Role**: Pixel decoder.
*   **Input**: Graph/world state (object embeddings, camera, time).
*   **Models**: Stable Diffusion, SDXL, Qwen-Image.
*   **Strategy**: Condition these models on the internal world state rather than just raw text.

## 2. Video Generation Layer
*   **Role**: High-fidelity video rendering from trajectories.
*   **Input**: Text prompt + predicted scene graph / trajectories.
*   **Models**: Open-Sora 2.0, CogVideoX, HunyuanVideo, Wan-2.1.
*   **Strategy**: Enforce consistency using the GNN-predicted physics.

## 3. 3D Scene / Graph Tools
*   **Role**: Representing and manipulating the Neural-3D graph.
*   **Tools**:
    *   **Preprocessing**: Open3D, PCL, CloudCompare.
    *   **Graph/Relations**: NetworkX, OpenUSD.
    *   **GNN Engine**: PyTorch Geometric (or DGL).

## 4. World-Model & Physics
*   **Role**: Simulating dynamics and structure.
*   **References**:
    *   "Graph Networks as Learnable Physics Engines for Inference and Control".
    *   Constraint-based graph network simulators.
*   **Implementation**: Adapt message-passing and loss functions from these works.

## 5. Scaling & Efficiency
*   **Role**: Handling complex dynamics efficiently.
*   **Technique**: Sparse Mixture-of-Experts (MoE).
*   **Reference**: Vision MoE / V-MoE.
*   **Implementation**: Use routing and load-balancing in the dynamics decoder.
