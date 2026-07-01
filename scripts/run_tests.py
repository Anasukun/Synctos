import os
import subprocess

classes_to_test = ["A", "B", "E", "F", "G", "I", "K", "N", "MINUM", "MAKAN", "SALAH", "SAYA", "TOLONG"]
base_dataset_path = r"C:\Users\anasa\OneDrive\Desktop\synctos\Datasets\Dataset_MSL\Dataset_MSL"

# Mapping to their parent folders based on earlier exploration
def find_image_for_class(cls_name):
    # Check Alphabet first
    alphabet_path = os.path.join(base_dataset_path, "Alphabet_MSL", cls_name)
    if os.path.exists(alphabet_path):
        for f in os.listdir(alphabet_path):
            if f.endswith(".jpg") or f.endswith(".png"):
                return os.path.join(alphabet_path, f)
                
    # Check SingleWord
    word_path = os.path.join(base_dataset_path, "SingleWord_MSL", cls_name)
    if os.path.exists(word_path):
        for f in os.listdir(word_path):
            if f.endswith(".jpg") or f.endswith(".png"):
                return os.path.join(word_path, f)
                
    return None

print("Starting inference tests...")
for cls in classes_to_test:
    img_path = find_image_for_class(cls)
    if img_path:
        print(f"\n--- Testing {cls} ---")
        print(f"Found image: {img_path}")
        subprocess.run([r".\venv\Scripts\python.exe", r"scripts\predict_static_from_image.py", "--image", img_path])
    else:
        print(f"Could not find image for {cls}")
