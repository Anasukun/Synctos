import os
import random
import csv
import json

DATASET_ROOT = r"C:\Users\anasa\OneDrive\Desktop\synctos\Datasets\Dataset_MSL_Version 2\Dataset_MSL_Version 2"
MANIFEST_PATH = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\static_real_validation_manifest.csv"
LABEL_GROUPS_PATH = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\checkpoints\static_mlp_robusthands_v2\label_groups.json"
CLASS_MAP_PATH = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\checkpoints\static_mlp_robusthands_v2\static_class_map.json"

def main():
    random.seed(42)  # Fixed seed for reproducible validation set
    
    # 1. Load the target 44 classes from the model's class map
    with open(CLASS_MAP_PATH, "r") as f:
        class_map = json.load(f)
    target_classes = set(class_map.keys())
    
    # 2. Map dataset folders to classes and groups
    groups = {
        "AlphabetsV2": "alphabet",
        "NumberV2": "number",
        "SingleWordsV2": "static_word"
    }
    
    manifest_rows = [["image_path", "label", "label_group"]]
    label_groups = {}
    
    class_image_counts = {}
    
    for category_folder, group_name in groups.items():
        cat_path = os.path.join(DATASET_ROOT, category_folder, category_folder)
        if not os.path.exists(cat_path):
            cat_path = os.path.join(DATASET_ROOT, category_folder)
            if not os.path.exists(cat_path):
                continue
            
        for class_name in os.listdir(cat_path):
            class_path = os.path.join(cat_path, class_name)
            if not os.path.isdir(class_path):
                continue
                
            # Handle naming discrepancies (e.g. dataset might have lowercase, but class map is uppercase)
            norm_class = class_name.upper()
            if norm_class not in target_classes:
                continue
                
            label_groups[norm_class] = group_name
            
            # Gather all images
            images = []
            for f in os.listdir(class_path):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    images.append(os.path.join(class_path, f))
                    
            # Sample max 20
            random.shuffle(images)
            selected = images[:20]
            
            class_image_counts[norm_class] = len(selected)
            
            for img_path in selected:
                manifest_rows.append([img_path, norm_class, group_name])
                
    # Check for missing classes
    missing = target_classes - set(label_groups.keys())
    if missing:
        print(f"WARNING: The following classes were not found in the raw dataset: {missing}")
        for m in missing:
            label_groups[m] = "unknown"
            
    # Save Manifest
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerows(manifest_rows)
        
    print(f"Generated manifest with {len(manifest_rows) - 1} images at {MANIFEST_PATH}")
    
    # Save Label Groups
    with open(LABEL_GROUPS_PATH, "w") as f:
        json.dump(label_groups, f, indent=4)
    print(f"Saved label groups to {LABEL_GROUPS_PATH}")
    
    # Print class counts
    print("\nClass Image Counts (Target: 20):")
    for cls, count in sorted(class_image_counts.items()):
        if count < 20:
            print(f" - {cls}: {count} (UNDER 20)")
            
if __name__ == "__main__":
    main()
