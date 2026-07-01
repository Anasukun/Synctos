import os
import json
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import glob
import cv2
import mediapipe as mp
from PIL import Image, ImageOps

import sys
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
from scripts.robust_hand_detector import RobustHandDetector, process_hands_to_tensor

LANDMARKS_OUT = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\robust_static_landmarks"
DATASET_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\Datasets"
mp_hands = mp.solutions.hands

def discover_items():
    items = []
    image_extensions = {'.jpg', '.jpeg', '.png'}
    dataset_group_names = {'Dataset_MSL', 'Dataset_MSL_Version 2', 'AlphabetsV2', 'NumberV2', 'SingleWordsV2'}
    
    sample_counter = 0
    for root, dirs, files in os.walk(DATASET_DIR):
        images = [f for f in files if os.path.splitext(f)[1].lower() in image_extensions]
        
        if len(images) > 0:
            parent_name = os.path.basename(os.path.dirname(root))
            folder_name = os.path.basename(root)
            
            if parent_name.endswith('_MSL') or parent_name in dataset_group_names:
                label = folder_name
                for img in images:
                    items.append({
                        "sample_id": f"static_{label}_{sample_counter}",
                        "label": label,
                        "source_type": "single_image",
                        "source_path": os.path.join(root, img)
                    })
                    sample_counter += 1
            else:
                label = parent_name
                items.append({
                    "sample_id": f"static_{label}_{sample_counter}",
                    "label": label,
                    "source_type": "frame_sequence",
                    "source_path": root
                })
                sample_counter += 1
    return items

worker_detector = None
worker_hands = None

def init_worker():
    global worker_detector, worker_hands
    worker_detector = RobustHandDetector()
    worker_hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, model_complexity=1)

def process_item(item):
    global worker_detector, worker_hands
    try:
        sample_id = item['sample_id']
        label = item['label']
        source_type = item['source_type']
        source_path = item['source_path']
        
        npy_out = os.path.join(LANDMARKS_OUT, f"{sample_id}.npy")
        json_out = os.path.join(LANDMARKS_OUT, f"{sample_id}.json")
        
        if os.path.exists(npy_out) and os.path.exists(json_out):
            return True
            
        all_landmarks = []
        
        if source_type == 'single_image':
            try:
                pil_img = Image.open(source_path)
                pil_img = ImageOps.exif_transpose(pil_img)
                pil_img = pil_img.convert("RGB")
            except Exception:
                return False
                
            raw_landmarks, best_result, _, _, _ = worker_detector.detect(pil_img, apply_correction=True)
            if raw_landmarks is not None:
                all_landmarks.append(raw_landmarks)
            
        elif source_type == 'frame_sequence':
            frames = sorted(glob.glob(os.path.join(source_path, "*.jpg")) + glob.glob(os.path.join(source_path, "*.png")))
            for f_path in frames:
                img = cv2.imread(f_path)
                if img is not None:
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    results = worker_hands.process(rgb)
                    if results.multi_hand_landmarks:
                        lm, _ = process_hands_to_tensor(results)
                        all_landmarks.append(lm)
                        
        if len(all_landmarks) > 0:
            arr = np.array(all_landmarks)
            np.save(npy_out, arr)
            
            metadata = {
                "sample_id": sample_id,
                "label": label,
                "source_type": source_type,
                "source_path": source_path,
                "num_frames": len(all_landmarks),
                "landmark_format": "Robust_Hands_21_RH_21_LH",
            }
            with open(json_out, 'w') as f:
                json.dump(metadata, f, indent=4)
                
        return True
    except Exception as e:
        print(f"Error processing {item['sample_id']}: {e}")
        return False

def main():
    os.makedirs(LANDMARKS_OUT, exist_ok=True)
    items = discover_items()
    print(f"Found {len(items)} samples to process.")
    
    num_cores = max(1, cpu_count() - 2)
    with Pool(processes=num_cores, initializer=init_worker) as pool:
        for _ in tqdm(pool.imap_unordered(process_item, items), total=len(items)):
            pass
            
    print("Robust Static landmarks extraction complete!")

if __name__ == "__main__":
    main()
