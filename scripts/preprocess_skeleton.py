import numpy as np
import json
import os

def normalize_skeleton(lm):
    """
    Normalizes the skeleton keypoints.
    lm is (T, V, C) where V=50, C=3
    """
    mid_shoulder = (lm[:, 45, :] + lm[:, 46, :]) / 2.0
    mid_shoulder = np.expand_dims(mid_shoulder, axis=1) # (T, 1, 3)
    
    lm_centered = lm - mid_shoulder
    
    shoulder_dist = np.linalg.norm(lm[:, 45, :] - lm[:, 46, :], axis=1) # (T,)
    shoulder_dist[shoulder_dist < 1e-5] = 1.0 # Prevent division by zero
    shoulder_dist = np.expand_dims(np.expand_dims(shoulder_dist, axis=1), axis=2) # (T, 1, 1)
    
    lm_normalized = lm_centered / shoulder_dist
    return lm_normalized

def load_label_map(checkpoint_dir="outputs/checkpoints"):
    class_map_path = os.path.join(checkpoint_dir, "class_map.json")
    if not os.path.exists(class_map_path):
        return None
    with open(class_map_path, "r") as f:
        # JSON keys are always strings, convert back to int if necessary, or just keep string indices and invert it
        class_map = json.load(f)
        label_to_idx = {v: int(k) for k, v in class_map.items()}
        return label_to_idx

def build_label_map_from_train(train_labels_path, checkpoint_dir="outputs/checkpoints"):
    with open(train_labels_path, "r") as f:
        labels = json.load(f)
    unique_labels = sorted(list(set(labels)))
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    class_map_path = os.path.join(checkpoint_dir, "class_map.json")
    with open(class_map_path, "w") as f:
        json.dump({i: c for i, c in enumerate(unique_labels)}, f, indent=4)
    return label_to_idx
