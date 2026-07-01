import torch
import numpy as np
import json
import os
from torch.utils.data import TensorDataset, DataLoader
from stgcn_models.stgcn import STGCN

GRAPH_OUT = "data/processed/graphs"
CHECKPOINT_DIR = "outputs/checkpoints"

def load_data(split_name):
    data_path = os.path.join(GRAPH_OUT, f"{split_name}_data.npy")
    label_path = os.path.join(GRAPH_OUT, f"{split_name}_labels.json")
    if not os.path.exists(data_path):
        return None, None, None
    X = np.load(data_path)
    with open(label_path, "r") as f:
        labels = json.load(f)
    unique_labels = sorted(list(set(labels)))
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    y = np.array([label_to_idx[l] for l in labels])
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long), unique_labels

def evaluate():
    X_val, y_val, classes = load_data("validation")
    if X_val is None:
        return
        
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    num_classes = 90
    model = STGCN(in_channels=3, num_class=num_classes, graph_args=None)
    
    checkpoint_path = os.path.join(CHECKPOINT_DIR, "motion_stgcn_best.pth")
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print("Successfully loaded latest high-score weights.")
    else:
        print("Checkpoint not found.")
        return
        
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            out = model(X_batch)
            _, pred = torch.max(out, 1)
            total += y_batch.size(0)
            correct += (pred == y_batch).sum().item()
            
    acc = correct / total if total > 0 else 0
    print(f"Latest Validation Accuracy: {acc * 100:.2f}%")

if __name__ == "__main__":
    evaluate()
