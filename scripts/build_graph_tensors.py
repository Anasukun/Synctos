import os
import json
import numpy as np
import sys

# Ensure scripts directory is in path to import preprocess_skeleton
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.preprocess_skeleton import normalize_skeleton

INDEX_FILE = "data/processed/indexes/dataset_index.json"
GRAPH_OUT = "data/processed/graphs"

def build_tensors():
    os.makedirs(GRAPH_OUT, exist_ok=True)
    if not os.path.exists(INDEX_FILE):
        return
        
    with open(INDEX_FILE, "r") as f:
        index = json.load(f)
        
    split_names = [
        "train", "validation", "test",
        "train_augmented", "validation_synthetic_stress", "test_synthetic_stress"
    ]
    for split_name in split_names:
        if split_name in ["train", "validation", "test"]:
            split_file = f"data/splits/{split_name}_split.json"
        elif split_name == "train_augmented":
            split_file = "data/splits/train_split_augmented.json"
        else:
            split_file = f"data/splits/{split_name.split('_')[0]}_split_synthetic_stress.json"

        if not os.path.exists(split_file):
            continue
            
        with open(split_file, "r") as f:
            split_data = json.load(f)
            
        static_tensors = []
        static_labels = []
        motion_tensors = []
        motion_labels = []
        
        for item in split_data:
            if "landmark_path" in item and os.path.exists(item["landmark_path"]):
                lm = np.load(item["landmark_path"])
                if len(lm.shape) != 3:
                    print(f"Skipping {item['filepath']} due to bad shape: {lm.shape}")
                    continue
                
                # Apply Mathematical Skeleton Normalization
                lm = normalize_skeleton(lm)
                
                # lm is shape (T, V, C)
                # Target: (C, T, V, M)
                lm = np.expand_dims(lm, axis=-1) # (T, V, C, M)
                lm = np.transpose(lm, (2, 0, 1, 3)) # (C, T, V, M)
                
                T = lm.shape[1]
                is_static = (item["type"] == "static")
                target_T = 16 if is_static else 64
                
                if T < target_T:
                    pad = np.zeros((3, target_T - T, 50, 1))
                    lm = np.concatenate((lm, pad), axis=1)
                elif T > target_T:
                    lm = lm[:, :target_T, :, :]
                    
                if is_static:
                    static_tensors.append(lm)
                    static_labels.append(item["label"])
                else:
                    motion_tensors.append(lm)
                    motion_labels.append(item["label"])
                
        if len(static_tensors) > 0:
            X_static = np.stack(static_tensors)
            np.save(os.path.join(GRAPH_OUT, f"{split_name}_static_data.npy"), X_static)
            with open(os.path.join(GRAPH_OUT, f"{split_name}_static_labels.json"), "w") as f:
                json.dump(static_labels, f)
            print(f"Saved {split_name} static tensor: {X_static.shape}")
            
        if len(motion_tensors) > 0:
            X_motion = np.stack(motion_tensors)
            np.save(os.path.join(GRAPH_OUT, f"{split_name}_motion_data.npy"), X_motion)
            with open(os.path.join(GRAPH_OUT, f"{split_name}_motion_labels.json"), "w") as f:
                json.dump(motion_labels, f)
            print(f"Saved {split_name} motion tensor: {X_motion.shape}")

if __name__ == "__main__":
    build_tensors()
