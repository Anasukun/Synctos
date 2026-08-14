import os
import json
import numpy as np
import sys

# Ensure scripts directory is in path to import preprocess_skeleton
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.preprocess_skeleton import normalize_skeleton

INDEX_FILE = "data/processed/indexes/dataset_index.json"
GRAPH_OUT = "data/processed/graphs"
MIN_VALID_MOTION_FRAMES = 8
MIN_VALID_STATIC_FRAMES = 1
EPS = 1e-6


def valid_hand_frame_count(lm):
    if lm.ndim != 3 or lm.shape[1] < 42:
        return 0
    hand_mask = np.linalg.norm(lm[:, :42, :], axis=-1) > EPS
    return int(np.sum(np.any(hand_mask, axis=1)))

def build_tensors():
    os.makedirs(GRAPH_OUT, exist_ok=True)
    if not os.path.exists(INDEX_FILE):
        return
        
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
        static_metadata = []
        motion_tensors = []
        motion_labels = []
        motion_metadata = []
        skipped = {"bad_shape": 0, "nonfinite": 0, "too_few_valid_frames": 0}
        
        for item in split_data:
            if "landmark_path" in item and os.path.exists(item["landmark_path"]):
                lm = np.load(item["landmark_path"])
                if len(lm.shape) != 3:
                    print(f"Skipping {item['filepath']} due to bad shape: {lm.shape}")
                    skipped["bad_shape"] += 1
                    continue
                if not np.all(np.isfinite(lm)):
                    skipped["nonfinite"] += 1
                    continue

                is_static = (item["type"] == "static")
                valid_frames = valid_hand_frame_count(lm)
                min_valid_frames = MIN_VALID_STATIC_FRAMES if is_static else MIN_VALID_MOTION_FRAMES
                if valid_frames < min_valid_frames:
                    skipped["too_few_valid_frames"] += 1
                    continue

                # Apply Mathematical Skeleton Normalization
                lm = normalize_skeleton(lm)
                
                # lm is shape (T, V, C)
                # Target: (C, T, V, M)
                lm = np.expand_dims(lm, axis=-1) # (T, V, C, M)
                lm = np.transpose(lm, (2, 0, 1, 3)) # (C, T, V, M)
                
                T = lm.shape[1]
                target_T = 16 if is_static else 64
                
                if T < target_T:
                    pad = np.zeros((3, target_T - T, 50, 1))
                    lm = np.concatenate((lm, pad), axis=1)
                elif T > target_T:
                    lm = lm[:, :target_T, :, :]
                    
                if is_static:
                    static_tensors.append(lm)
                    static_labels.append(item["label"])
                    static_metadata.append({
                        "filepath": item.get("filepath", ""),
                        "label": item["label"],
                        "valid_frame_count": valid_frames,
                        "split_group": item.get("split_group", item.get("recording_id", "")),
                        "signer_id": item.get("signer_id", "unknown"),
                        "signer_group": item.get("signer_group", "unknown"),
                        "signer_id_source": item.get("signer_id_source", "unknown"),
                        "session_id": item.get("session_id", "unknown"),
                        "source": item.get("source", "unknown"),
                    })
                else:
                    motion_tensors.append(lm)
                    motion_labels.append(item["label"])
                    motion_metadata.append({
                        "filepath": item.get("filepath", ""),
                        "label": item["label"],
                        "valid_frame_count": valid_frames,
                        "split_group": item.get("split_group", item.get("recording_id", "")),
                        "signer_id": item.get("signer_id", "unknown"),
                        "signer_group": item.get("signer_group", "unknown"),
                        "signer_id_source": item.get("signer_id_source", "unknown"),
                        "session_id": item.get("session_id", "unknown"),
                        "source": item.get("source", "unknown"),
                    })
                
        if len(static_tensors) > 0:
            X_static = np.stack(static_tensors)
            np.save(os.path.join(GRAPH_OUT, f"{split_name}_static_data.npy"), X_static)
            with open(os.path.join(GRAPH_OUT, f"{split_name}_static_labels.json"), "w") as f:
                json.dump(static_labels, f)
            with open(os.path.join(GRAPH_OUT, f"{split_name}_static_metadata.json"), "w") as f:
                json.dump(static_metadata, f, indent=2)
            print(f"Saved {split_name} static tensor: {X_static.shape}")
            
        if len(motion_tensors) > 0:
            X_motion = np.stack(motion_tensors)
            np.save(os.path.join(GRAPH_OUT, f"{split_name}_motion_data.npy"), X_motion)
            with open(os.path.join(GRAPH_OUT, f"{split_name}_motion_labels.json"), "w") as f:
                json.dump(motion_labels, f)
            with open(os.path.join(GRAPH_OUT, f"{split_name}_motion_metadata.json"), "w") as f:
                json.dump(motion_metadata, f, indent=2)
            print(f"Saved {split_name} motion tensor: {X_motion.shape}")

        if any(skipped.values()):
            print(f"Skipped in {split_name}: {skipped}")

if __name__ == "__main__":
    build_tensors()
