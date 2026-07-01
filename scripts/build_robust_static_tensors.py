import os
import glob
import json
import numpy as np
import argparse
from sklearn.model_selection import train_test_split

import sys
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
from scripts.static_preprocessing import preprocess_static_sample

def augment_static_tensors(X, y, class_map):
    weak_classes = {'A', 'G', 'E', 'F', 'B', 'K', 'H', 'N', 'I'}
    idx_to_class = {v: k for k, v in class_map.items()}
    
    augmented_X = []
    augmented_y = []
    
    for i in range(len(X)):
        tensor = X[i] # (1, 50, 4)
        label = y[i]
        cls_name = idx_to_class[label]
        
        augmented_X.append(tensor)
        augmented_y.append(label)
        
        num_augments = 3 if cls_name in weak_classes else 1
        
        for _ in range(num_augments):
            aug_tensor = np.copy(tensor)
            scale = np.random.uniform(0.9, 1.1)
            aug_tensor *= scale
            jitter = np.random.normal(0, 0.01, size=aug_tensor.shape)
            aug_tensor += jitter
            theta = np.random.uniform(-0.26, 0.26)
            c, s = np.cos(theta), np.sin(theta)
            R_z = np.array([
                [c, -s, 0],
                [s,  c, 0],
                [0,  0, 1]
            ])
            pts = aug_tensor[0, :, :3]
            mask = ~np.all(pts == 0.0, axis=-1)
            aug_tensor[0, mask, :3] = np.dot(pts[mask], R_z.T)
            
            augmented_X.append(aug_tensor)
            augmented_y.append(label)
            
    return np.array(augmented_X), np.array(augmented_y)

def build_tensors(landmarks_dir, processed_dir, splits_dir, outputs_dir, reports_dir):
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(splits_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    json_files = glob.glob(os.path.join(landmarks_dir, "*.json"))
    if not json_files:
        print("No extracted landmarks found.")
        return
        
    data_list = []
    labels_list = []
    unique_classes = set()
    
    audit_stats = {}
    
    print(f"Loading and cleaning {len(json_files)} samples...")
    for j_path in json_files:
        with open(j_path, 'r') as f:
            meta = json.load(f)
            
        sample_id = meta['sample_id']
        label = meta['label']
        unique_classes.add(label)
        
        if label not in audit_stats:
            audit_stats[label] = {"Original": 0, "Valid": 0, "Corrupted": 0, "RH_only": 0, "LH_only": 0, "Both": 0}
            
        audit_stats[label]["Original"] += 1
        
        npy_path = os.path.join(landmarks_dir, f"{sample_id}.npy")
        if not os.path.exists(npy_path):
            audit_stats[label]["Corrupted"] += 1
            continue
            
        landmarks = np.load(npy_path)
        processed, h_type = preprocess_static_sample(landmarks, target_frames=1)
        
        if processed is None:
            audit_stats[label]["Corrupted"] += 1
        else:
            audit_stats[label]["Valid"] += 1
            audit_stats[label][h_type] += 1
            data_list.append(processed)
            labels_list.append(label)
            
    if not data_list:
        print("No valid data loaded after cleaning.")
        return
        
    data = np.array(data_list)
    
    audit_report_path = os.path.join(reports_dir, "robust_static_cleaned_audit.md")
    with open(audit_report_path, 'w') as f:
        f.write("# Robust Cleaned Dataset Audit Report\n\n")
        f.write("| Class | Original | Valid | Corrupted | RH Only | LH Only | Both |\n")
        f.write("|-------|----------|-------|-----------|---------|---------|------|\n")
        for cls in sorted(audit_stats.keys()):
            s = audit_stats[cls]
            f.write(f"| {cls} | {s['Original']} | {s['Valid']} | {s['Corrupted']} | {s['RH_only']} | {s['LH_only']} | {s['Both']} |\n")
            
    sorted_classes = sorted(list(unique_classes))
    class_map = {cls_name: i for i, cls_name in enumerate(sorted_classes)}
    
    class_map_path = os.path.join(outputs_dir, "robust_static_class_map.json")
    with open(class_map_path, 'w') as f:
        json.dump(class_map, f, indent=4)
        
    labels = np.array([class_map[lbl] for lbl in labels_list])
    
    X_train, X_temp, y_train, y_temp = train_test_split(data, labels, test_size=0.3, random_state=42, stratify=labels)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"Pre-augmentation Train shapes: {X_train.shape}, {y_train.shape}")
    X_train, y_train = augment_static_tensors(X_train, y_train, class_map)
    print(f"Post-augmentation Train shapes: {X_train.shape}, {y_train.shape}")
    
    np.save(os.path.join(processed_dir, "robust_static_train_data.npy"), X_train)
    np.save(os.path.join(processed_dir, "robust_static_train_labels.npy"), y_train)
    np.save(os.path.join(processed_dir, "robust_static_validation_data.npy"), X_val)
    np.save(os.path.join(processed_dir, "robust_static_validation_labels.npy"), y_val)
    np.save(os.path.join(processed_dir, "robust_static_test_data.npy"), X_test)
    np.save(os.path.join(processed_dir, "robust_static_test_labels.npy"), y_test)
    
    with open(os.path.join(splits_dir, "robust_static_train_split.json"), 'w') as f: json.dump({"count": len(y_train)}, f)
    with open(os.path.join(splits_dir, "robust_static_validation_split.json"), 'w') as f: json.dump({"count": len(y_val)}, f)
    with open(os.path.join(splits_dir, "robust_static_test_split.json"), 'w') as f: json.dump({"count": len(y_test)}, f)
    
    feature_config = {
        "preprocessing_version": "v3_robust_hands",
        "input_channels": 4,
        "landmark_node_convention": "50_nodes_pose33_lh21_rh21",
        "detector": "RobustHandDetector",
        "geometric_features": "Wrist-relative normalized distance (Channel 4)",
    }
    ckpt_dir = os.path.join(outputs_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, "robust_static_feature_config.json"), 'w') as f:
        json.dump(feature_config, f, indent=4)
        
    print(f"Data built and saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--landmarks_dir", type=str, default=r"C:\Users\anasa\OneDrive\Desktop\synctos\data\robust_static_landmarks")
    parser.add_argument("--processed_dir", type=str, default=r"C:\Users\anasa\OneDrive\Desktop\synctos\data\robust_processed")
    parser.add_argument("--splits_dir", type=str, default=r"C:\Users\anasa\OneDrive\Desktop\synctos\data\robust_splits")
    parser.add_argument("--outputs_dir", type=str, default=r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs")
    parser.add_argument("--reports_dir", type=str, default=r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\reports")
    args = parser.parse_args()
    
    build_tensors(args.landmarks_dir, args.processed_dir, args.splits_dir, args.outputs_dir, args.reports_dir)
