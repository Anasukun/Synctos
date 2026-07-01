import os
import json
import random

INDEX_FILE = "data/processed/indexes/dataset_index.json"
TRAIN_SPLIT = "data/splits/train_split.json"
VAL_SPLIT = "data/splits/validation_split.json"
TEST_SPLIT = "data/splits/test_split.json"

def create_splits():
    os.makedirs("data/splits", exist_ok=True)
    
    if not os.path.exists(INDEX_FILE):
        print("Index not found. Run build_index.py first.")
        return
        
    with open(INDEX_FILE, "r") as f:
        index = json.load(f)
        
    # PATCH FOR QUICK PROTOTYPE
    processed_index = []
    for item in index:
        outpath = os.path.join("data/processed/landmarks", os.path.basename(item["filepath"]) + ".npy")
        if os.path.exists(outpath):
            item["landmark_path"] = outpath
            processed_index.append(item)
    index = processed_index
        
    has_signers = any(x['signer_id'] != "unknown" for x in index)
    
    if has_signers:
        print("Signer IDs found. Performing signer-independent split.")
        signers = list(set([x['signer_id'] for x in index]))
        random.shuffle(signers)
        
        # 70% train, 15% val, 15% test
        n_train = int(0.7 * len(signers))
        n_val = int(0.15 * len(signers))
        
        train_signers = set(signers[:n_train])
        val_signers = set(signers[n_train:n_train+n_val])
        test_signers = set(signers[n_train+n_val:])
        
        train_set = [x for x in index if x['signer_id'] in train_signers]
        val_set = [x for x in index if x['signer_id'] in val_signers]
        test_set = [x for x in index if x['signer_id'] in test_signers]
        
    else:
        print("No Signer IDs. Falling back to random hash-based split (PROTOTYPE ONLY).")
        random.shuffle(index)
        n = len(index)
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)
        
        train_set = index[:n_train]
        val_set = index[n_train:n_train+n_val]
        test_set = index[n_train+n_val:]
        
    with open(TRAIN_SPLIT, "w") as f: json.dump(train_set, f, indent=4)
    with open(VAL_SPLIT, "w") as f: json.dump(val_set, f, indent=4)
    with open(TEST_SPLIT, "w") as f: json.dump(test_set, f, indent=4)
    
    print(f"Splits created: Train({len(train_set)}) Val({len(val_set)}) Test({len(test_set)})")

if __name__ == "__main__":
    create_splits()
