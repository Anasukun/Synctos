import os
import random
import shutil

TARGET_CLASSES = ["A", "B", "E", "F", "G", "I", "K", "N", "S", "T", "MAKAN", "MINUM", "SALAH", "SAYA", "TOLONG"]
BASE_DATASET = r"C:\Users\anasa\OneDrive\Desktop\synctos\Datasets\Dataset_MSL\Dataset_MSL"
OUT_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\static_image_validation"
NUM_IMAGES = 15
SEED = 42

def main():
    random.seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    
    total_copied = 0
    for cls in TARGET_CLASSES:
        cls_out_dir = os.path.join(OUT_DIR, cls)
        os.makedirs(cls_out_dir, exist_ok=True)
        
        # Find class folder
        found_dir = None
        for sub in ["Alphabet_MSL", "SingleWord_MSL"]:
            candidate = os.path.join(BASE_DATASET, sub, cls)
            if os.path.exists(candidate):
                found_dir = candidate
                break
                
        if found_dir is None:
            print(f"Warning: Could not find dataset folder for class {cls}")
            continue
            
        # Get all images
        all_imgs = [f for f in os.listdir(found_dir) if f.lower().endswith(('.jpg', '.png'))]
        if len(all_imgs) < NUM_IMAGES:
            print(f"Warning: Class {cls} only has {len(all_imgs)} images, less than {NUM_IMAGES}. Using all.")
            selected = all_imgs
        else:
            selected = random.sample(all_imgs, NUM_IMAGES)
            
        for img in selected:
            src = os.path.join(found_dir, img)
            dst = os.path.join(cls_out_dir, img)
            shutil.copy(src, dst)
            
        print(f"Copied {len(selected)} images for class {cls}")
        total_copied += len(selected)
        
    print(f"\nSuccessfully copied {total_copied} images to {OUT_DIR}")

if __name__ == "__main__":
    main()
