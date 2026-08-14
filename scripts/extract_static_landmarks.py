import cv2
import mediapipe as mp
import numpy as np
import os
import json
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import glob

mp_holistic = mp.solutions.holistic if hasattr(mp, 'solutions') else None
if mp_holistic is None:
    from mediapipe.python.solutions import holistic as mp_holistic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANDMARKS_OUT = os.path.join(ROOT, "data", "static_landmarks")
DATASET_DIR = os.path.join(ROOT, "Datasets")

def extract_landmarks_from_results(results):
    # 21 RH, 21 LH, 8 Pose
    rh_data = np.zeros((21, 3))
    lh_data = np.zeros((21, 3))
    pose_data = np.zeros((8, 3))
    
    missing_points = 0
    total_points = 50
    
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            rh_data[i] = [lm.x, lm.y, lm.z]
    else:
        missing_points += 21
            
    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            lh_data[i] = [lm.x, lm.y, lm.z]
    else:
        missing_points += 21
            
    if results.pose_landmarks:
        indices = [0, 2, 5, 11, 12, 13, 14]
        for i, idx in enumerate(indices):
            lm = results.pose_landmarks.landmark[idx]
            pose_data[i] = [lm.x, lm.y, lm.z]
        l_hip = results.pose_landmarks.landmark[23]
        r_hip = results.pose_landmarks.landmark[24]
        pose_data[7] = [(l_hip.x + r_hip.x)/2, (l_hip.y + r_hip.y)/2, (l_hip.z + r_hip.z)/2]
    else:
        missing_points += 8
        
    landmarks = np.concatenate((rh_data, lh_data, pose_data))
    return landmarks, missing_points, total_points

def process_item(item):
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
        total_missing = 0
        total_pts = 0
        
        if source_type == 'single_image':
            img = cv2.imread(source_path)
            if img is not None:
                with mp_holistic.Holistic(static_image_mode=True, min_detection_confidence=0.5) as holistic:
                    results = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    lm, m_pts, t_pts = extract_landmarks_from_results(results)
                    all_landmarks.append(lm)
                    total_missing += m_pts
                    total_pts += t_pts
        elif source_type == 'frame_sequence':
            frames = sorted(glob.glob(os.path.join(source_path, "*.jpg")) + glob.glob(os.path.join(source_path, "*.png")))
            with mp_holistic.Holistic(static_image_mode=False, min_detection_confidence=0.5) as holistic:
                for f_path in frames:
                    img = cv2.imread(f_path)
                    if img is not None:
                        results = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                        lm, m_pts, t_pts = extract_landmarks_from_results(results)
                        all_landmarks.append(lm)
                        total_missing += m_pts
                        total_pts += t_pts
                        
        if len(all_landmarks) > 0:
            arr = np.array(all_landmarks)
            np.save(npy_out, arr)
            
            missing_ratio = total_missing / max(1, total_pts)
            
            metadata = {
                "sample_id": sample_id,
                "label": label,
                "source_type": source_type,
                "source_path": source_path,
                "num_frames": len(all_landmarks),
                "landmark_format": "21_RH_21_LH_8_POSE",
                "has_missing_keypoints": missing_ratio > 0,
                "missing_keypoint_ratio": float(missing_ratio)
            }
            with open(json_out, 'w') as f:
                json.dump(metadata, f, indent=4)
        return True
    except Exception as e:
        print(f"Error processing {item['sample_id']}: {e}")
        return False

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

def main():
    os.makedirs(LANDMARKS_OUT, exist_ok=True)
    items = discover_items()
    print(f"Found {len(items)} samples to process.")
    
    num_cores = max(1, cpu_count() - 2)
    with Pool(processes=num_cores) as pool:
        for _ in tqdm(pool.imap_unordered(process_item, items), total=len(items)):
            pass
            
    print("Static landmarks extraction complete!")

if __name__ == "__main__":
    main()
