import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset

GRAPH_OUT = "data/processed/graphs"
CHECKPOINT_DIR = "outputs/checkpoints"

def build_label_map(train_labels_path):
    with open(train_labels_path, "r") as f:
        labels = json.load(f)
    unique_labels = sorted(list(set(labels)))
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    class_map_path = os.path.join(CHECKPOINT_DIR, "class_map.json")
    with open(class_map_path, "w") as f:
        json.dump({i: c for i, c in enumerate(unique_labels)}, f, indent=4)
    return label_to_idx

def load_label_map():
    class_map_path = os.path.join(CHECKPOINT_DIR, "class_map.json")
    if not os.path.exists(class_map_path):
        return None
    with open(class_map_path, "r") as f:
        class_map = json.load(f)
        # JSON keys are strings, values are class names
        label_to_idx = {v: int(k) for k, v in class_map.items()}
        return label_to_idx

def load_split_data(split_name, data_type="motion", label_to_idx=None):
    """
    Loads data and labels for a given split and type (motion/static).
    If label_to_idx is provided, uses it. Otherwise returns raw string labels.
    """
    data_path = os.path.join(GRAPH_OUT, f"{split_name}_{data_type}_data.npy")
    label_path = os.path.join(GRAPH_OUT, f"{split_name}_{data_type}_labels.json")
    
    if not os.path.exists(data_path) or not os.path.exists(label_path):
        return None, None
        
    X = np.load(data_path)
    with open(label_path, "r") as f:
        labels = json.load(f)
        
    if label_to_idx is not None:
        # Check for missing labels
        missing_labels = set(labels) - set(label_to_idx.keys())
        if missing_labels:
            print(f"WARNING: Found {len(missing_labels)} labels in {split_name} that do not exist in the training class map!")
            print(f"Missing labels: {list(missing_labels)[:10]}")

        # Filter out labels not in label_to_idx (rare but possible in validation)
        # The checklist says "Missing classes in validation or test data", we should at least check
        valid_indices = [i for i, l in enumerate(labels) if l in label_to_idx]
        if len(valid_indices) < len(labels):
            missing = len(labels) - len(valid_indices)
            print(f"Warning: {missing} samples in {split_name} have labels not in training set.")
        
        y = np.array([label_to_idx[labels[i]] for i in valid_indices])
        X = X[valid_indices]
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    
    return torch.tensor(X, dtype=torch.float32), labels
