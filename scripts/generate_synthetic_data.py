import os
import sys
import json
import numpy as np
import random
import uuid
import matplotlib.pyplot as plt
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bim_graph.graph_definition import INWARD_EDGES

TARGET_CLASSES = ['bawa', 'makan', 'kesakitan', 'bola']
TARGET_SAMPLES_PER_CLASS = 50
MAX_VARIANTS_PER_SAMPLE = 5

DEFAULT_SPLITS = ["train"]
DATA_DIR = "data/synthetic_landmarks"
PREVIEW_DIR = "outputs/reports/previews"

def get_mask(skeleton):
    # True if keypoint is NOT exactly (0,0,0)
    return np.linalg.norm(skeleton, axis=-1) > 1e-6

def temporal_warp(skeleton, speed_factor):
    T, V, C = skeleton.shape
    new_T = int(T / speed_factor)
    if new_T < 2: return skeleton
    new_indices = np.linspace(0, T - 1, new_T)
    new_skeleton = np.zeros((new_T, V, C))
    
    mask = np.linalg.norm(skeleton, axis=-1) > 1e-6 # (T, V)
    closest_old_t = np.clip(np.round(new_indices).astype(int), 0, T - 1)
    
    for v in range(V):
        valid_frames = np.where(mask[:, v])[0]
        if len(valid_frames) == 0: continue
            
        valid_vals = skeleton[valid_frames, v, :]
        new_mask = mask[closest_old_t, v]
        
        for c in range(C):
            if len(valid_frames) == 1:
                interp_vals = np.ones(new_T) * valid_vals[0, c]
            else:
                interp_vals = np.interp(new_indices, valid_frames, valid_vals[:, c])
            new_skeleton[:, v, c] = np.where(new_mask, interp_vals, 0.0)
            
    return new_skeleton

def spatial_scale(skeleton, scale_factor, mask):
    new_skel = skeleton.copy()
    valid_pts = skeleton[mask]
    if len(valid_pts) == 0: return new_skel
    center = np.mean(valid_pts, axis=0) # (3,)
    new_skel[mask] = (skeleton[mask] - center) * scale_factor + center
    return new_skel

def add_jitter(skeleton, noise_std, mask):
    new_skel = skeleton.copy()
    noise = np.random.normal(0, noise_std, skeleton.shape)
    new_skel[mask] = skeleton[mask] + noise[mask]
    return new_skel

def rotate_y(skeleton, angle_degrees, mask):
    angle_rad = np.radians(angle_degrees)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    rot = np.array([[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]])
    new_skel = skeleton.copy()
    valid_coords = skeleton[mask] # (N, 3)
    if len(valid_coords) > 0:
        new_skel[mask] = np.dot(valid_coords, rot.T)
    return new_skel

def plot_skeleton(ax, frame, title):
    mask = np.linalg.norm(frame, axis=-1) > 1e-6
    valid_pts = frame[mask]
    
    # Plot edges
    for (i, j) in INWARD_EDGES:
        if mask[i] and mask[j]:
            ax.plot([frame[i, 0], frame[j, 0]], [frame[i, 1], frame[j, 1]], 'gray', alpha=0.6)
            
    # Plot joints
    if len(valid_pts) > 0:
        ax.scatter(valid_pts[:, 0], valid_pts[:, 1], s=10, c='red')
    
    ax.set_title(title, fontsize=8)
    ax.invert_yaxis()

def generate_previews(orig_skel, aug_skel, cls, split_name, scale, rot_y):
    # Plot 5 frames across time
    T_orig = orig_skel.shape[0]
    T_aug = aug_skel.shape[0]
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    
    # Calculate global bounds for fair comparison
    mask_orig = np.linalg.norm(orig_skel, axis=-1) > 1e-6
    mask_aug = np.linalg.norm(aug_skel, axis=-1) > 1e-6
    all_pts = np.vstack([orig_skel[mask_orig], aug_skel[mask_aug]])
    if len(all_pts) > 0:
        min_x, max_x = np.min(all_pts[:,0]) - 0.1, np.max(all_pts[:,0]) + 0.1
        min_y, max_y = np.min(all_pts[:,1]) - 0.1, np.max(all_pts[:,1]) + 0.1
    else:
        min_x, max_x, min_y, max_y = -1, 1, -1, 1
        
    for idx, t_frac in enumerate(np.linspace(0, 1, 5)):
        t_o = min(int(t_frac * T_orig), T_orig-1)
        t_a = min(int(t_frac * T_aug), T_aug-1)
        
        ax_o = axes[0, idx]
        ax_a = axes[1, idx]
        
        plot_skeleton(ax_o, orig_skel[t_o], f"Orig T={t_o}")
        plot_skeleton(ax_a, aug_skel[t_a], f"Aug T={t_a}")
        
        ax_o.set_xlim(min_x, max_x)
        ax_o.set_ylim(max_y, min_y) # inverted
        ax_a.set_xlim(min_x, max_x)
        ax_a.set_ylim(max_y, min_y)
        
    plt.suptitle(f"Class: {cls} | Scale: {scale:.2f} | RotY: {rot_y:.1f}°")
    plt.tight_layout()
    plt.savefig(os.path.join(PREVIEW_DIR, f"{cls}_{split_name}_preview.png"), dpi=150)
    plt.close()

def generate_synthetic_data(include_stress_splits=False):
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    splits = ["train", "validation", "test"] if include_stress_splits else DEFAULT_SPLITS
    for split_name in splits:
        split_file = f"data/splits/{split_name}_split.json"
        if not os.path.exists(split_file): continue
            
        with open(split_file, "r") as f:
            original_data = json.load(f)
            
        class_items = {cls: [] for cls in TARGET_CLASSES}
        for item in original_data:
            if item["label"] in TARGET_CLASSES:
                class_items[item["label"]].append(item)
                
        synthetic_additions = []
        
        for cls, items in class_items.items():
            if not items: continue
            current_count = len(items)
            needed = TARGET_SAMPLES_PER_CLASS - current_count
            if needed <= 0: continue
            
            num_to_generate = min(needed, current_count * MAX_VARIANTS_PER_SAMPLE)
            print(f"Generating {num_to_generate} synthetic samples for {cls} ({split_name} split)...")
            
            preview_saved = False
            for i in range(num_to_generate):
                src_item = random.choice(items)
                src_path = src_item.get("landmark_path")
                if not src_path or not os.path.exists(src_path): continue
                    
                skeleton = np.load(src_path) # (T, V, C)
                
                seed = random.randint(0, 1000000)
                np.random.seed(seed)
                random.seed(seed)
                
                speed = random.uniform(0.8, 1.2)
                scale = random.uniform(0.9, 1.1)
                rot_y = random.uniform(-15.0, 15.0)
                jitter = random.uniform(0.005, 0.02)
                
                aug_skeleton = temporal_warp(skeleton, speed)
                mask = get_mask(aug_skeleton)
                aug_skeleton = spatial_scale(aug_skeleton, scale, mask)
                aug_skeleton = rotate_y(aug_skeleton, rot_y, mask)
                aug_skeleton = add_jitter(aug_skeleton, jitter, mask)
                
                syn_id = str(uuid.uuid4())[:8]
                new_filename = f"{src_item.get('signer_id', 'unknown')}_{cls}_synthetic_{syn_id}.npy"
                new_filepath = os.path.join(DATA_DIR, new_filename)
                
                np.save(new_filepath, aug_skeleton)
                
                metadata = {
                    "signer_id": src_item.get("signer_id", "unknown"),
                    "label": cls,
                    "type": src_item["type"],
                    "landmark_path": new_filepath.replace("\\", "/"),
                    "is_synthetic": True,
                    "source_filepath": src_item.get("filepath", ""),
                    "source_recording_id": src_item.get("recording_id", ""),
                    "source_split_group": src_item.get("split_group", ""),
                    "augmentation_config": {
                        "seed": seed,
                        "temporal_speed": round(speed, 2),
                        "spatial_scale": round(scale, 2),
                        "rotation_y_deg": round(rot_y, 2),
                        "jitter_std": round(jitter, 3)
                    }
                }
                synthetic_additions.append(metadata)
                
                if not preview_saved and aug_skeleton.shape[0] > 0:
                    generate_previews(skeleton, aug_skeleton, cls, split_name, scale, rot_y)
                    preview_saved = True
                    
        out_split_name = "train_split_augmented.json" if split_name == "train" else f"{split_name}_split_synthetic_stress.json"
        out_split_path = os.path.join("data/splits", out_split_name)
        with open(out_split_path, "w") as f:
            json.dump(original_data + synthetic_additions, f, indent=4)
        print(f"Created {out_split_path} with {len(original_data + synthetic_additions)} total samples.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-stress-splits",
        action="store_true",
        help="Also create synthetic validation/test stress artifacts. Official evaluation stays on clean validation/test splits.",
    )
    args = parser.parse_args()
    generate_synthetic_data(include_stress_splits=args.include_stress_splits)
