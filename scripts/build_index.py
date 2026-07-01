import os
import json
import glob

RAW_DIR = "data/raw"
INDEX_FILE = "data/processed/indexes/dataset_index.json"

def get_files_by_ext(directory, extensions):
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(directory, f"**/*.{ext}"), recursive=True))
    return files

def build_index():
    os.makedirs(os.path.dirname(INDEX_FILE), exist_ok=True)
    
    videos = get_files_by_ext(RAW_DIR, ["mp4", "mov", "avi"])
    images = get_files_by_ext(RAW_DIR, ["jpg", "jpeg", "png"])
    landmarks = get_files_by_ext(RAW_DIR, ["npy", "npz"])
    
    index = []
    
    for f in videos + images + landmarks:
        # Simple parsing logic (can be expanded based on specific dataset structure)
        fname = os.path.basename(f)
        parent = os.path.basename(os.path.dirname(f))
        
        # Assumption: The parent directory name is often the class label
        label = parent if parent != "raw" else "unknown"
        
        type_ = "dynamic" if f in videos else ("static" if f in images else "processed")
        
        index.append({
            "filepath": f,
            "label": label,
            "type": type_,
            "signer_id": "unknown", # To be parsed from filename if available
            "source": f.split(os.sep)[2] if len(f.split(os.sep)) > 2 else "local",
            "review_status": "pending"
        })
        
    with open(INDEX_FILE, "w") as out:
        json.dump(index, out, indent=4)
        
    print(f"Built index with {len(index)} samples. Saved to {INDEX_FILE}")

if __name__ == "__main__":
    build_index()
