import os
import glob
import json
import numpy as np
from sklearn.model_selection import train_test_split
from static_preprocessing import preprocess_static_sample

LANDMARKS_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\static_landmarks"
PROCESSED_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\processed"
SPLITS_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\splits"
OUTPUTS_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs"
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")

def augment_static_tensors(X, y, class_map):
    """
    Applies targeted augmentation to X_train.
    X shape: (N, 1, 50, C) where C=4 (x,y,z,dist).
    """
    weak_classes = {'A', 'G', 'E', 'F', 'B', 'K', 'H', 'N', 'I'}
    idx_to_class = {v: k for k, v in class_map.items()}
    
    augmented_X = []
    augmented_y = []
    
    for i in range(len(X)):
        tensor = X[i] # (1, 50, 4)
        label = y[i]
        cls_name = idx_to_class[label]
        
        # Always keep original
        augmented_X.append(tensor)
        augmented_y.append(label)
        
        # Determine number of augments
        num_augments = 3 if cls_name in weak_classes else 1
        
        for _ in range(num_augments):
            # Copy tensor
            aug_tensor = np.copy(tensor)
            
            # 1. Scaling (0.9 to 1.1)
            scale = np.random.uniform(0.9, 1.1)
            aug_tensor *= scale
            
            # 2. Jitter (add small noise to all channels)
            jitter = np.random.normal(0, 0.01, size=aug_tensor.shape)
            aug_tensor += jitter
            
            # 3. 3D Rotation (only on x,y,z which are channels 0,1,2)
            # Small rotation around Z axis (in-plane)
            theta = np.random.uniform(-0.26, 0.26) # +/- 15 degrees
            c, s = np.cos(theta), np.sin(theta)
            R_z = np.array([
                [c, -s, 0],
                [s,  c, 0],
                [0,  0, 1]
            ])
            # Apply to non-zero points
            pts = aug_tensor[0, :, :3]
            mask = ~np.all(pts == 0.0, axis=-1)
            aug_tensor[0, mask, :3] = np.dot(pts[mask], R_z.T)
            
            augmented_X.append(aug_tensor)
            augmented_y.append(label)
            
    return np.array(augmented_X), np.array(augmented_y)

def build_tensors():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(SPLITS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    json_files = glob.glob(os.path.join(LANDMARKS_DIR, "*.json"))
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
        
        npy_path = os.path.join(LANDMARKS_DIR, f"{sample_id}.npy")
        if not os.path.exists(npy_path):
            audit_stats[label]["Corrupted"] += 1
            continue
            
        landmarks = np.load(npy_path)
        
        # Preprocess: Clean -> Handedness -> Geometric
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
        
    data = np.array(data_list) # shape: (N, 1, 50, C)
    
    # Write Audit Report
    audit_report_path = os.path.join(REPORTS_DIR, "static_cleaned_audit.md")
    with open(audit_report_path, 'w') as f:
        f.write("# Cleaned Dataset Audit Report\n\n")
        f.write("| Class | Original | Valid | Corrupted | RH Only | LH Only | Both |\n")
        f.write("|-------|----------|-------|-----------|---------|---------|------|\n")
        for cls in sorted(audit_stats.keys()):
            s = audit_stats[cls]
            f.write(f"| {cls} | {s['Original']} | {s['Valid']} | {s['Corrupted']} | {s['RH_only']} | {s['LH_only']} | {s['Both']} |\n")
            
    # Class Map
    sorted_classes = sorted(list(unique_classes))
    class_map = {cls_name: i for i, cls_name in enumerate(sorted_classes)}
    
    class_map_path = os.path.join(OUTPUTS_DIR, "static_class_map.json")
    with open(class_map_path, 'w') as f:
        json.dump(class_map, f, indent=4)
        
    labels = np.array([class_map[lbl] for lbl in labels_list])
    
    # Split
    X_train, X_temp, y_train, y_temp = train_test_split(data, labels, test_size=0.3, random_state=42, stratify=labels)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    # Augment ONLY Train
    print(f"Pre-augmentation Train shapes: {X_train.shape}, {y_train.shape}")
    X_train, y_train = augment_static_tensors(X_train, y_train, class_map)
    print(f"Post-augmentation Train shapes: {X_train.shape}, {y_train.shape}")
    
    # Save Tensors
    np.save(os.path.join(PROCESSED_DIR, "static_train_data.npy"), X_train)
    np.save(os.path.join(PROCESSED_DIR, "static_train_labels.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "static_validation_data.npy"), X_val)
    np.save(os.path.join(PROCESSED_DIR, "static_validation_labels.npy"), y_val)
    np.save(os.path.join(PROCESSED_DIR, "static_test_data.npy"), X_test)
    np.save(os.path.join(PROCESSED_DIR, "static_test_labels.npy"), y_test)
    
    # Save Split Info
    with open(os.path.join(SPLITS_DIR, "static_train_split.json"), 'w') as f: json.dump({"count": len(y_train)}, f)
    with open(os.path.join(SPLITS_DIR, "static_validation_split.json"), 'w') as f: json.dump({"count": len(y_val)}, f)
    with open(os.path.join(SPLITS_DIR, "static_test_split.json"), 'w') as f: json.dump({"count": len(y_test)}, f)
    
    # Save Feature Config
    feature_config = {
        "preprocessing_version": "v2_safe_handedness",
        "input_channels": 4,
        "landmark_node_convention": "50_nodes_pose33_lh21_rh21",
        "handedness_normalization": "Safe (Mirror LH->RH, Keep RH, Keep Both)",
        "corruption_filtering_rule": "Remove if both hands are [0,0,0]",
        "geometric_features": "Wrist-relative normalized distance (Channel 4)",
        "augmentation_settings": "Scale(0.9-1.1), Jitter(0.01), 3D Z-Rotation(+/- 15deg). Applied 3x to weak classes, 1x to others."
    }
    os.makedirs(os.path.join(OUTPUTS_DIR, "checkpoints"), exist_ok=True)
    with open(os.path.join(OUTPUTS_DIR, "checkpoints", "static_feature_config.json"), 'w') as f:
        json.dump(feature_config, f, indent=4)
        
    print(f"Data built and saved.")

if __name__ == "__main__":
    build_tensors()

