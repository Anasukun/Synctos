import os
import numpy as np
import matplotlib.pyplot as plt
from bim_graph.graph_definition import INWARD_EDGES

GRAPH_OUT = "data/processed/graphs"
REPORT_DIR = "outputs/reports"

def visualize_skeleton():
    os.makedirs(REPORT_DIR, exist_ok=True)
    data_path = os.path.join(GRAPH_OUT, "train_motion_data.npy")
    if not os.path.exists(data_path):
        print("Data not found.")
        return
        
    X = np.load(data_path)
    # Shape is (N, C, T, V, M)
    sample = X[0, :, :, :, 0] # (C, T, V)
    
    # Select 4 frames to visualize (e.g. 0, 15, 30, 45)
    frames = [0, 15, 30, 45]
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for idx, t in enumerate(frames):
        if t >= sample.shape[1]:
            break
        ax = axes[idx]
        frame_data = sample[:, t, :] # (C, V)
        
        # Plot nodes
        # C is 3 (x, y, z). We plot x and y. Note: usually y is inverted in image coords.
        xs = frame_data[0, :]
        ys = -frame_data[1, :]
        
        ax.scatter(xs, ys, s=10, c='red')
        
        # Plot edges
        for (i, j) in INWARD_EDGES:
            ax.plot([xs[i], xs[j]], [ys[i], ys[j]], c='blue', alpha=0.6)
            
        ax.set_title(f"Frame {t}")
        ax.set_aspect('equal')
        ax.axis('off')
        
    plt.tight_layout()
    out_path = os.path.join(REPORT_DIR, "skeleton_sample.png")
    plt.savefig(out_path)
    print(f"Saved visualization to {out_path}")

if __name__ == "__main__":
    visualize_skeleton()
