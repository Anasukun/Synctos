import cv2
import mediapipe as mp
import numpy as np
import os
import json
import sys
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.landmark_paths import DEFAULT_LANDMARKS_OUT, resolve_landmark_path

mp_holistic = mp.solutions.holistic if hasattr(mp, 'solutions') else None
if mp_holistic is None:
    from mediapipe.python.solutions import holistic as mp_holistic

INDEX_FILE = "data/processed/indexes/dataset_index.json"
LANDMARKS_OUT = DEFAULT_LANDMARKS_OUT

def extract_landmarks_from_results(results):
    # 21 RH, 21 LH, 8 Pose
    rh_data = np.zeros((21, 3))
    lh_data = np.zeros((21, 3))
    pose_data = np.zeros((8, 3))
    
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            rh_data[i] = [lm.x, lm.y, lm.z]
            
    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            lh_data[i] = [lm.x, lm.y, lm.z]
            
    if results.pose_landmarks:
        # NOSE, L_EYE, R_EYE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, TORSO (approx midpoint of hips)
        indices = [0, 2, 5, 11, 12, 13, 14]
        for i, idx in enumerate(indices):
            lm = results.pose_landmarks.landmark[idx]
            pose_data[i] = [lm.x, lm.y, lm.z]
        # Torso ref
        l_hip = results.pose_landmarks.landmark[23]
        r_hip = results.pose_landmarks.landmark[24]
        pose_data[7] = [(l_hip.x + r_hip.x)/2, (l_hip.y + r_hip.y)/2, (l_hip.z + r_hip.z)/2]
        
    return np.concatenate((rh_data, lh_data, pose_data))

def process_video(filepath):
    cap = cv2.VideoCapture(filepath)
    frames_landmarks = []
    
    # Initialize holistic ONCE per video for massive speedup
    with mp_holistic.Holistic(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            lm = extract_landmarks_from_results(results)
            frames_landmarks.append(lm)
    cap.release()
    return np.array(frames_landmarks)

def process_single_item(item):
    try:
        if item["type"] == "dynamic" and item["filepath"].lower().endswith((".mp4", ".mov", ".avi")):
            allow_legacy = item.get("signer_id_source") != "collection_directory_pending_review"
            outpath = resolve_landmark_path(item, LANDMARKS_OUT, allow_legacy=allow_legacy)
            if os.path.exists(outpath):
                item["landmark_path"] = outpath
                return item
                
            lm = process_video(item["filepath"])
            np.save(outpath, lm)
            item["landmark_path"] = outpath
            return item
            
        elif item["type"] == "static" and item["filepath"].lower().endswith((".jpg", ".jpeg", ".png")):
            allow_legacy = item.get("signer_id_source") != "collection_directory_pending_review"
            outpath = resolve_landmark_path(item, LANDMARKS_OUT, allow_legacy=allow_legacy)
            if os.path.exists(outpath):
                item["landmark_path"] = outpath
                return item
                
            img = cv2.imread(item["filepath"])
            if img is not None:
                with mp_holistic.Holistic(static_image_mode=True, min_detection_confidence=0.5) as holistic:
                    results = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    lm = extract_landmarks_from_results(results)
                # repeat 16 times for static sign processing
                lm = np.tile(lm, (16, 1, 1))
                np.save(outpath, lm)
                item["landmark_path"] = outpath
            return item
            
    except Exception as e:
        print(f"Error processing {item['filepath']}: {e}")
        
    return item

def process_dataset():
    os.makedirs(LANDMARKS_OUT, exist_ok=True)
    if not os.path.exists(INDEX_FILE):
        return
        
    with open(INDEX_FILE, "r") as f:
        index = json.load(f)
        
    # Leave 2 cores free so the PC doesn't lag/freeze for the user
    num_cores = max(1, cpu_count() - 2)
    print(f"Starting Turbo Boost Extraction on {num_cores} CPU cores...")
    
    processed_index = []
    
    with Pool(processes=num_cores) as pool:
        # Use imap to show progress bar
        for result in tqdm(pool.imap(process_single_item, index), total=len(index)):
            processed_index.append(result)
                
    with open(INDEX_FILE, "w") as f:
        json.dump(processed_index, f, indent=4)
    print("Dataset extraction completely finished!")

if __name__ == "__main__":
    process_dataset()
