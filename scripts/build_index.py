import os
import json
import glob
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.generalization_utils import parse_recording_metadata

RAW_DIR = "data/raw"
INDEX_FILE = "data/processed/indexes/dataset_index.json"


def parse_collection_path(filepath):
    """Parse data/raw/realworld/<site>/<signer>/<session>/<label>/<file>."""
    parts = os.path.normpath(filepath).split(os.sep)
    lowered = [part.casefold() for part in parts]
    try:
        raw_index = lowered.index("raw")
    except ValueError:
        return None
    expected = raw_index + 6
    if raw_index + 1 >= len(parts) or lowered[raw_index + 1] != "realworld" or len(parts) != expected + 1:
        return None
    site_id, signer_id, session_id, label = parts[raw_index + 2:raw_index + 6]
    return {
        "site_id": site_id,
        "signer_id": signer_id,
        "session_id": session_id,
        "label": label,
    }

def get_files_by_ext(directory, extensions):
    files = {}
    for ext in extensions:
        for path in glob.glob(os.path.join(directory, f"**/*.{ext}"), recursive=True):
            files[os.path.normcase(os.path.abspath(path))] = path
        for path in glob.glob(os.path.join(directory, f"**/*.{ext.upper()}"), recursive=True):
            files[os.path.normcase(os.path.abspath(path))] = path
    return sorted(files.values(), key=os.path.normcase)

def build_index():
    os.makedirs(os.path.dirname(INDEX_FILE), exist_ok=True)
    
    videos = get_files_by_ext(RAW_DIR, ["mp4", "mov", "avi"])
    images = get_files_by_ext(RAW_DIR, ["jpg", "jpeg", "png"])
    landmarks = get_files_by_ext(RAW_DIR, ["npy", "npz"])
    
    index = []
    
    for f in videos + images + landmarks:
        # Simple parsing logic (can be expanded based on specific dataset structure)
        parent = os.path.basename(os.path.dirname(f))
        
        # Assumption: The parent directory name is often the class label
        label = parent if parent != "raw" else "unknown"
        
        type_ = "dynamic" if f in videos else ("static" if f in images else "processed")
        
        path_parts = os.path.normpath(f).split(os.sep)
        source = "local"
        if "raw" in path_parts:
            raw_index = path_parts.index("raw")
            if raw_index + 2 < len(path_parts):
                source = path_parts[raw_index + 2]

        collection_meta = parse_collection_path(f)
        if collection_meta:
            label = collection_meta["label"]
            source = collection_meta["site_id"]
            stem = os.path.splitext(os.path.basename(f))[0]
            recording_meta = {
                "signer_id": collection_meta["signer_id"],
                "session_id": collection_meta["session_id"],
                "take_id": stem,
                "recording_id": f"{source}|{label}|{collection_meta['signer_id']}|{collection_meta['session_id']}|{stem}",
                "session_group": f"{collection_meta['signer_id']}|session:{collection_meta['session_id']}",
                "signer_group": collection_meta["signer_id"],
            }
            signer_id_source = "collection_directory_pending_review"
            site_id = collection_meta["site_id"]
        else:
            recording_meta = parse_recording_metadata(f, label, source)
            signer_id_source = "filename_heuristic"
            site_id = source

        index.append({
            "filepath": f,
            "label": label,
            "type": type_,
            "signer_id": recording_meta["signer_id"],
            "session_id": recording_meta["session_id"],
            "take_id": recording_meta["take_id"],
            "recording_id": recording_meta["recording_id"],
            "session_group": recording_meta["session_group"],
            "signer_group": recording_meta["signer_group"],
            "signer_id_source": signer_id_source,
            "source": source,
            "site_id": site_id,
            "review_status": "pending"
        })
        
    with open(INDEX_FILE, "w") as out:
        json.dump(index, out, indent=4)
        
    print(f"Built index with {len(index)} samples. Saved to {INDEX_FILE}")

if __name__ == "__main__":
    build_index()
