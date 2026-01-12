import torch
import torch.nn as nn
import torch.optim as optim
from visualfram.models.core import VisualFramCore
from torch_geometric.data import Data
import numpy as np

def compute_edges(positions, radius=1.0):
    # positions: [num_nodes, 3]
    # Simple distance-based edge generation
    # Not efficient for large N, but fine for MVP N<20
    num_nodes = positions.size(0)
    dist_matrix = torch.cdist(positions, positions)

    # Adjacency
    adj = (dist_matrix < radius) & (dist_matrix > 0)
    edge_index = adj.nonzero().t()
    return edge_index

def train():
    # Load Data
    try:
        dataset = torch.load('visualfram/data/dataset.pt') # List of tensors [T, N, 12]
    except FileNotFoundError:
        print("Dataset not found. Run generate_data.py first.")
        return

    # Hyperparams
    input_dim = 15
    hidden_dim = 64
    output_dim = 15
    seq_len = 5 # Lookback window
    batch_size = 1 # Process one sequence at a time for simplicity (variable node count)
    lr = 1e-3
    epochs = 5

    model = VisualFramCore(input_dim, hidden_dim, output_dim, seq_len)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()

    # Use a subset for faster training in demo environment
    dataset = dataset[:10]
    print(f"Starting training on {len(dataset)} sequences...")

    for epoch in range(epochs):
        total_loss = 0
        count = 0

        for seq_idx, seq_tensor in enumerate(dataset):
            # seq_tensor: [T_total, N, D] (where D=15)
            T_total, N, D = seq_tensor.size()

            # Create sliding windows
            for t in range(T_total - seq_len):
                # Input: t to t+seq_len-1
                # Target: t+seq_len

                x_seq = seq_tensor[t : t+seq_len] # [seq_len, N, D]
                target = seq_tensor[t+seq_len]    # [N, D]

                # Compute edges for each frame in input
                edge_index_seq = []
                for frame_idx in range(seq_len):
                    pos = x_seq[frame_idx, :, :3] # x,y,z
                    edge_index = compute_edges(pos)
                    edge_index_seq.append(edge_index)

                optimizer.zero_grad()
                pred = model.forward_sequence(x_seq, edge_index_seq)

                # Loss on Position and Velocity only (first 6 dims)
                # We want to predict dynamics
                loss = criterion(pred[:, :6], target[:, :6])

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                count += 1

        avg_loss = total_loss / count
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")

    # Save model
    torch.save(model.state_dict(), 'visualfram/models/visualfram_core.pth')
    print("Model saved.")

if __name__ == "__main__":
    train()
