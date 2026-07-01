import os
import cv2
import json
import torch
import numpy as np
import sys
import mediapipe as mp

sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
from scripts.static_preprocessing import preprocess_static_sample
from scripts.train_static_mlp import StaticMLP
from scripts.extract_static_landmarks import extract_landmarks_from_results

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

OUTPUTS_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs"
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")
MODEL_DIR = os.path.join(CKPT_DIR, "static_mlp_clean_v1")
CLASS_MAP_PATH = os.path.join(MODEL_DIR, "static_class_map.json")
CONFIG_PATH = os.path.join(MODEL_DIR, "static_feature_config.json")

def main(threshold=0.70):
    if not os.path.exists(CLASS_MAP_PATH):
        print("Class map not found.")
        return
        
    with open(CLASS_MAP_PATH, 'r') as f:
        class_map = json.load(f)
    inv_map = {v: k for k, v in class_map.items()}
    num_classes = len(class_map)
    
    in_channels = 4
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, 'r') as f:
            config = json.load(f)
            in_channels = config.get("input_channels", 4)
            
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = os.path.join(MODEL_DIR, "static_mlp_best.pth")
    if not os.path.exists(ckpt_path):
        print("Model checkpoint not found at", ckpt_path)
        return
        
    input_dim = 50 * in_channels
    model = StaticMLP(input_dim=input_dim, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    print("--- LIVE STATIC INFERENCE STARTED ---")
    print("Press 'q' to quit.")

    with mp_holistic.Holistic(
        static_image_mode=False, 
        model_complexity=1, 
        min_detection_confidence=0.5, 
        min_tracking_confidence=0.5) as holistic:
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Flip horizontally for selfie-view display
            frame = cv2.flip(frame, 1)
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            
            results = holistic.process(image_rgb)
            
            image_rgb.flags.writeable = True
            annotated_img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            
            # Draw landmarks
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(annotated_img, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(annotated_img, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(annotated_img, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            # Extract landmarks
            landmarks, _, _ = extract_landmarks_from_results(results)
            
            # Preprocess
            processed, h_type = preprocess_static_sample(landmarks, target_frames=1)
            
            prediction_text = "No Hands / Unclear"
            color = (0, 0, 255) # Red

            if processed is not None:
                # MLP inference
                mlp_input = processed.flatten()
                mlp_input = np.expand_dims(mlp_input, axis=0) # (1, 200)
                input_tensor = torch.FloatTensor(mlp_input).to(device)
                
                with torch.no_grad():
                    outputs = model(input_tensor)
                    probs = torch.softmax(outputs, dim=1)[0]
                    
                top_prob, top_idx = torch.topk(probs, 1)
                p = top_prob.item()
                idx = top_idx.item()
                
                if p >= threshold:
                    prediction_text = f"{inv_map[idx]} ({p:.2f})"
                    color = (0, 255, 0) # Green
                else:
                    prediction_text = f"Uncertain ({p:.2f})"
                    color = (0, 255, 255) # Yellow

            # Draw prediction text on frame
            cv2.rectangle(annotated_img, (0,0), (640, 40), (0,0,0), -1)
            cv2.putText(annotated_img, f'Sign: {prediction_text}', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
            
            cv2.imshow('Live Static Sign Detection', annotated_img)
            
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
