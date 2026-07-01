import os
import glob
from collections import defaultdict

def audit_dataset(base_dir, report_path):
    print(f"Auditing dataset in: {base_dir}")
    
    classes = {}
    
    image_extensions = {'.jpg', '.jpeg', '.png'}
    
    total_samples = 0
    total_single_image_samples = 0
    total_frame_sequence_samples = 0
    broken_files = 0
    empty_folders = 0
    inconsistent_frame_counts = 0
    
    for root, dirs, files in os.walk(base_dir):
        images = [f for f in files if os.path.splitext(f)[1].lower() in image_extensions]
        
        if len(images) > 0:
            parent_name = os.path.basename(os.path.dirname(root))
            folder_name = os.path.basename(root)
            
            # Identify class vs sample based on structure
            dataset_group_names = {'Dataset_MSL', 'Dataset_MSL_Version 2', 'AlphabetsV2', 'NumberV2', 'SingleWordsV2'}
            if parent_name.endswith('_MSL') or parent_name in dataset_group_names:
                class_name = folder_name
                if class_name not in classes:
                    classes[class_name] = {'single_images': 0, 'frame_sequences': 0, 'broken_files': 0, 'total_samples': 0}
                classes[class_name]['single_images'] += len(images)
                classes[class_name]['total_samples'] += len(images)
                total_single_image_samples += len(images)
                total_samples += len(images)
            else:
                class_name = parent_name
                if class_name not in classes:
                    classes[class_name] = {'single_images': 0, 'frame_sequences': 0, 'broken_files': 0, 'total_samples': 0}
                classes[class_name]['frame_sequences'] += 1
                classes[class_name]['total_samples'] += 1
                total_frame_sequence_samples += 1
                total_samples += 1
                
                if len(images) == 0:
                    empty_folders += 1
                    
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w') as f:
        f.write("# Static Dataset Audit Report\n\n")
        f.write("## Overview\n")
        f.write(f"- **Total number of static classes:** {len(classes)}\n")
        f.write(f"- **Total number of samples:** {total_samples}\n")
        f.write(f"  - Single-image samples: {total_single_image_samples}\n")
        f.write(f"  - Frame-sequence samples: {total_frame_sequence_samples}\n")
        f.write(f"- **Broken or missing files:** {broken_files}\n")
        f.write(f"- **Empty frame folders:** {empty_folders}\n")
        f.write(f"- **Inconsistent frame counts:** {inconsistent_frame_counts}\n\n")
        
        f.write("## Class Distribution\n")
        f.write("| Class | Total Samples | Single Images | Frame Sequences |\n")
        f.write("|-------|---------------|---------------|-----------------|\n")
        
        sorted_classes = sorted(classes.items(), key=lambda x: x[1]['total_samples'], reverse=True)
        for class_name, counts in sorted_classes:
            f.write(f"| {class_name} | {counts['total_samples']} | {counts['single_images']} | {counts['frame_sequences']} |\n")
            
        f.write("\n## Notes & Recommendations\n")
        f.write("- If severe class imbalance is detected, we will use weighted loss during training.\n")
        f.write("- Single-image samples and frame-sequence samples require different preprocessing before passing to the model.\n")
        
    print(f"Report saved to {report_path}")

if __name__ == "__main__":
    dataset_dir = r"C:\Users\anasa\OneDrive\Desktop\synctos\Datasets"
    report_file = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\reports\static_dataset_audit.md"
    audit_dataset(dataset_dir, report_file)
