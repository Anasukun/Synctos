import cv2
import mediapipe as mp
import numpy as np
import torch
import json
import os
from collections import deque

from stgcn_models.stgcn import STGCN

CHECKPOINT_DIR = "outputs/checkpoints"
MODEL_PATH = os.path.join(CHECKPOINT_DIR, "motion_stgcn_best.pth")
CLASS_MAP_PATH = os.path.join(CHECKPOINT_DIR, "class_map.json")

# Initialize MediaPipe
mp_holistic = mp.solutions.holistic if hasattr(mp, 'solutions') else None
if mp_holistic is None:
    from mediapipe.python.solutions import holistic as mp_holistic
mp_drawing = mp.solutions.drawing_utils

def load_model():
    with open(CLASS_MAP_PATH, "r") as f:
        class_map = json.load(f)
    
    num_classes = len(class_map)
    model = STGCN(in_channels=3, num_class=num_classes, graph_args=None, edge_importance_weighting=True)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()
    
    return model, class_map

def extract_landmarks(results):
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
        indices = [0, 2, 5, 11, 12, 13, 14]
        for i, idx in enumerate(indices):
            lm = results.pose_landmarks.landmark[idx]
            pose_data[i] = [lm.x, lm.y, lm.z]
        l_hip = results.pose_landmarks.landmark[23]
        r_hip = results.pose_landmarks.landmark[24]
        pose_data[7] = [(l_hip.x + r_hip.x)/2, (l_hip.y + r_hip.y)/2, (l_hip.z + r_hip.z)/2]
        
    return np.concatenate((rh_data, lh_data, pose_data))

def normalize_skeleton(lm):
    # lm is (64, 50, 3)
    # Find mid-shoulder (Index 45: L_SHOULDER, Index 46: R_SHOULDER)
    mid_shoulder = (lm[:, 45, :] + lm[:, 46, :]) / 2.0
    mid_shoulder = np.expand_dims(mid_shoulder, axis=1) # (64, 1, 3)
    
    # Center the skeleton
    lm_centered = lm - mid_shoulder
    
    # Calculate shoulder width for scaling
    shoulder_dist = np.linalg.norm(lm[:, 45, :] - lm[:, 46, :], axis=1) # (64,)
    shoulder_dist[shoulder_dist < 1e-5] = 1.0 # Prevent division by zero
    shoulder_dist = np.expand_dims(np.expand_dims(shoulder_dist, axis=1), axis=2) # (64, 1, 1)
    
    # Scale the skeleton
    lm_normalized = lm_centered / shoulder_dist
    return lm_normalized

def main():
    print("Loading AI Model and weights...")
    model, class_map = load_model()
    print("Model loaded successfully!")
    
    # We buffer 64 frames for inference
    buffer_length = 64
    frames_buffer = deque(maxlen=buffer_length)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    current_prediction = "Waiting for motion..."
    confidence = 0.0

    print("Starting webcam... Press 'q' to quit.")
    
    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as holistic:
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Flip image horizontally for a selfie-view display
            frame = cv2.flip(frame, 1)
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            
            # Make mediapipe prediction
            results = holistic.process(image)
            
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # Draw landmarks
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                
            # Extract mathematical landmarks
            lm = extract_landmarks(results)
            frames_buffer.append(lm)
            
            # Run inference if we have enough frames
            if len(frames_buffer) == buffer_length:
                # Shape: (64, 50, 3)
                lm_array = np.array(frames_buffer)
                
                # Apply the exact same normalization used in training
                lm_array = normalize_skeleton(lm_array)
                
                # Transform to (1, C, T, V, M)
                lm_array = np.expand_dims(lm_array, axis=-1) # (64, 50, 3, 1)
                lm_array = np.transpose(lm_array, (2, 0, 1, 3)) # (3, 64, 50, 1)
                lm_array = np.expand_dims(lm_array, axis=0) # (1, 3, 64, 50, 1)
                
                tensor = torch.tensor(lm_array, dtype=torch.float32)
                
                with torch.no_grad():
                    out = model(tensor)
                    probs = torch.nn.functional.softmax(out, dim=1)
                    conf, pred_idx = torch.max(probs, 1)
                    
                    confidence = conf.item()
                    if confidence > 0.6:
                        # Map index string "0", "1" etc from json to int, then to label
                        idx_str = str(pred_idx.item())
                        if idx_str in class_map:
                            current_prediction = class_map[idx_str]
                    else:
                        current_prediction = "Uncertain..."

            # Display prediction
            cv2.rectangle(image, (0,0), (640, 40), (0,0,0), -1)
            cv2.putText(image, f"Sign: {current_prediction.upper()} ({confidence*100:.1f}%)", 
                        (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            
            cv2.imshow('Sign Language AI', image)
            
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
