import os
import glob
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANDMARKS_DIR = os.path.join(ROOT, "data", "static_landmarks")
REPORT_PATH = os.path.join(ROOT, "outputs", "reports", "static_handedness_audit.md")

def main():
    json_files = glob.glob(os.path.join(LANDMARKS_DIR, "*.json"))
    
    class_stats = {}
    
    for j_path in json_files:
        with open(j_path, 'r') as f:
            meta = json.load(f)
            
        sample_id = meta['sample_id']
        label = meta['label']
        
        if label not in class_stats:
            class_stats[label] = {"LH_only": 0, "RH_only": 0, "Both": 0, "None": 0, "Total": 0}
            
        npy_path = os.path.join(LANDMARKS_DIR, f"{sample_id}.npy")
        if not os.path.exists(npy_path):
            continue
            
        landmarks = np.load(npy_path)
        class_stats[label]["Total"] += 1
        
        # Landmarks shape is (V, 3) or (1, V, 3)
        if landmarks.ndim == 3:
            landmarks = landmarks[0]
            
        # Left Hand: indices 0-20
        # Right Hand: indices 21-41
        lh_valid = np.any(landmarks[0:21] != 0.0)
        rh_valid = np.any(landmarks[21:42] != 0.0)
        
        if lh_valid and rh_valid:
            class_stats[label]["Both"] += 1
        elif lh_valid:
            class_stats[label]["LH_only"] += 1
        elif rh_valid:
            class_stats[label]["RH_only"] += 1
        else:
            class_stats[label]["None"] += 1

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, 'w') as f:
        f.write("# Handedness Audit Report\n\n")
        f.write("| Class | Total | RH Only | LH Only | Both Hands | None/Corrupted |\n")
        f.write("|-------|-------|---------|---------|------------|----------------|\n")
        
        for cls_name in sorted(class_stats.keys()):
            stats = class_stats[cls_name]
            f.write(f"| {cls_name} | {stats['Total']} | {stats['RH_only']} | {stats['LH_only']} | {stats['Both']} | {stats['None']} |\n")
            
    print(f"Audit complete. Report saved to {REPORT_PATH}")

if __name__ == "__main__":
    main()
