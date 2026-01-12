import torch
import numpy as np
from visualfram.models.core import VisualFramCore
from train import compute_edges
import matplotlib.pyplot as plt

def evaluate():
    # Load Model
    model = VisualFramCore(input_dim=15, hidden_dim=64, output_dim=15, seq_len=5)
    model.load_state_dict(torch.load('visualfram/models/visualfram_core.pth'))
    model.eval()

    # Load Data (Use the 11th sequence, unseen during training subset)
    try:
        dataset = torch.load('visualfram/data/dataset.pt')
    except FileNotFoundError:
        print("Dataset not found.")
        return

    if len(dataset) < 11:
        print("Not enough data for hold-out evaluation.")
        test_seq = dataset[0] # Fallback
    else:
        test_seq = dataset[10]

    seq_len = 5
    T_total, N, D = test_seq.size()

    predictions = []
    ground_truth = []

    print(f"Evaluating on sequence with {N} objects over {T_total} steps...")

    # Run rolling prediction
    # Start with ground truth history, then predict next step.
    # For a stricter test, we could autoregressively feed predictions back in.
    # For this verification, let's do one-step-ahead prediction first to verify physics learning.

    total_mse = 0
    count = 0

    with torch.no_grad():
        for t in range(T_total - seq_len):
            x_seq = test_seq[t : t+seq_len]
            target = test_seq[t+seq_len]

            edge_index_seq = []
            for frame_idx in range(seq_len):
                pos = x_seq[frame_idx, :, :3]
                edge_index = compute_edges(pos)
                edge_index_seq.append(edge_index)

            pred = model.forward_sequence(x_seq, edge_index_seq)

            # Record pos
            predictions.append(pred[:, :3].numpy())
            ground_truth.append(target[:, :3].numpy())

            loss = torch.mean((pred[:, :6] - target[:, :6])**2)
            total_mse += loss.item()
            count += 1

    avg_mse = total_mse / count
    print(f"Average MSE (One-step ahead): {avg_mse:.6f}")

    # Qualitative Check
    print("\nSample Trajectory (Object 0):")
    print("Step | Pred (x,y,z) | True (x,y,z) | Diff")
    for i in range(0, min(10, count)):
        p = predictions[i][0]
        g = ground_truth[i][0]
        diff = np.linalg.norm(p - g)
        print(f"{i:4d} | {p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f} | {g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f} | {diff:.4f}")

if __name__ == "__main__":
    evaluate()
