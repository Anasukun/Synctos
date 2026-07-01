import os
import cv2
import glob
import json
import torch
import numpy as np
import argparse
import mediapipe as mp
from static_preprocessing import preprocess_static_sample
from train_static_temporal_classifier import StaticTemporalClassifier

mp_holistic = mp.solutions.holistic if hasattr(mp, 'solutions') else None
if mp_holistic is None:
    from mediapipe.python.solutions import holistic as mp_holistic

OUTPUTS_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs"
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")
CLASS_MAP_PATH = os.path.join(OUTPUTS_DIR, "static_class_map.json")

def predict_from_frames(folder_path, threshold=0.70):
    if not os.path.exists(CLASS_MAP_PATH):
        print("Class map not found.")
        return
        
    with open(CLASS_MAP_PATH, 'r') as f:
        class_map = json.load(f)
    inv_map = {v: k for k, v in class_map.items()}
    num_classes = len(class_map)
    
    frames = sorted(glob.glob(os.path.join(folder_path, "*.jpg")) + glob.glob(os.path.join(folder_path, "*.png")))
    if not frames:
        print(f"No images found in {folder_path}")
        return
        
    # Extract landmarks
    from extract_static_landmarks import extract_landmarks_from_results
    all_landmarks = []
    with mp_holistic.Holistic(static_image_mode=False, min_detection_confidence=0.5) as holistic:
        for f_path in frames:
            img = cv2.imread(f_path)
            if img is not None:
                results = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                lm, _, _ = extract_landmarks_from_results(results)
                all_landmarks.append(lm)
                
    if not all_landmarks:
        print("Failed to extract any landmarks.")
        return
        
    # Preprocess
    landmarks_arr = np.array(all_landmarks)
    processed = preprocess_static_sample(landmarks_arr, target_frames=16) # (16, 50, 3)
    input_tensor = torch.FloatTensor(processed).unsqueeze(0) # (1, 16, 50, 3)
    input_dim = 150 # (50 * 3)
    
    # Load model (Assuming Temporal Classifier for frames)
    ckpt_path = os.path.join(CKPT_DIR, "static_temporal_best.pth")
    if not os.path.exists(ckpt_path):
        print("Model checkpoint not found.")
        return
        
    model = StaticTemporalClassifier(input_dim=input_dim, num_classes=num_classes)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.eval()
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        
    top3_prob, top3_idx = torch.topk(probs, 3)
    
    print("\n--- Static Inference Results (Frames) ---")
    print(f"Class Map Used: {CLASS_MAP_PATH}")
    print(f"Processed Tensor Shape: {input_tensor.shape}")
    print("Top-3 Predictions:")
    for i in range(3):
        idx = top3_idx[i].item()
        p = top3_prob[i].item()
        print(f"  {i+1}. {inv_map[idx]} ({p:.4f})")
        
    top1_p = top3_prob[0].item()
    if top1_p < threshold:
        print(f"\nFinal output: uncertain / try again (Confidence {top1_p:.4f} < {threshold})")
    else:
        print(f"\nFinal output: {inv_map[top3_idx[0].item()]}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=str, required=True, help="Path to folder containing ordered frames")
    args = parser.parse_args()
    predict_from_frames(args.frames)
