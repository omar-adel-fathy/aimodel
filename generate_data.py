import numpy as np
import torch
import os
from visualfram.simulation.physics_engine import PhysicsSim
from tqdm import tqdm

def generate_dataset(num_sequences=100, steps_per_seq=100, save_path='visualfram/data/dataset.pt'):
    sim = PhysicsSim(gui=False)

    all_sequences = []

    print(f"Generating {num_sequences} sequences...")
    for _ in tqdm(range(num_sequences)):
        sim.create_scene(num_spheres=np.random.randint(3, 6))

        sequence_states = []
        # Warmup
        for _ in range(20):
            sim.step()

        # Record
        for _ in range(steps_per_seq):
            sim.step()
            state = sim.get_state() # Shape: (N_objects, 12)
            sequence_states.append(state)

        all_sequences.append(sequence_states)

    sim.disconnect()

    # Convert to Tensor
    # Because number of objects varies, we might want to pad or store as list of tensors.
    # For MVP simplicity, let's fix object count or handle variable size.
    # The 'state' is numpy array.

    # Let's verify variable size support.
    # If we want to batch efficiently, usually we group by same graph size or use PyG Batching.
    # For storage, a list of (T, N, D) tensors is fine.

    data = []
    for seq in all_sequences:
        # seq is list of (N, 12) arrays. N is constant within a sequence.
        seq_tensor = torch.tensor(np.array(seq), dtype=torch.float32)
        data.append(seq_tensor)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(data, save_path)
    print(f"Saved dataset to {save_path}")

if __name__ == "__main__":
    generate_dataset()
