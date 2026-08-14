import os
import cv2
import json
import torch
import numpy as np
import argparse
import sys
import time
from collections import deque, Counter
import mediapipe as mp
from PIL import Image, ImageOps

# Local imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
from scripts.static_preprocessing import preprocess_static_sample
from scripts.preprocess_skeleton import normalize_skeleton
from scripts.robust_hand_detector import RobustHandDetector
from scripts.predict_video import load_motion_model as load_grouped_motion_model

try:
    from stgcn_models.static_mlp import StaticMLP
except ImportError:
    StaticMLP = None

# Global setup
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")

mp_holistic = mp.solutions.holistic
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def load_static_model():
    model_dir = os.path.join(CKPT_DIR, "static_mlp_robusthands_v2")
    class_map_path = os.path.join(model_dir, "static_class_map.json")
    config_path = os.path.join(model_dir, "robust_static_feature_config.json")
    ckpt_path = os.path.join(model_dir, "static_mlp_best.pth")
    # Load formal groups from configs now
    label_groups_path = os.path.join(PROJECT_ROOT, "configs", "static_label_groups.json")
    
    with open(class_map_path, 'r') as f:
        class_map = json.load(f)
    inv_map = {v: k for k, v in class_map.items()}
    
    in_channels = 4
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            in_channels = json.load(f).get("input_channels", 4)
            
    label_groups = {}
    if os.path.exists(label_groups_path):
        with open(label_groups_path, 'r') as f:
            label_groups = json.load(f)
            
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StaticMLP(input_dim=50*in_channels, num_classes=len(class_map)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return model, inv_map, label_groups, device

def load_motion_model():
    model, idx_to_label, temporal_length, feature_mode, device = load_grouped_motion_model()
    if feature_mode != "coords":
        raise RuntimeError("Interactive motion modes currently support coordinate-only grouped checkpoints.")
    class_map = {str(idx): label for idx, label in idx_to_label.items()}
    return model, class_map, device, temporal_length

def extract_motion_landmarks(results):
    rh_data, lh_data, pose_data = np.zeros((21, 3)), np.zeros((21, 3)), np.zeros((8, 3))
    has_hand = False
    
    if results.right_hand_landmarks:
        has_hand = True
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            rh_data[i] = [lm.x, lm.y, lm.z]
    if results.left_hand_landmarks:
        has_hand = True
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            lh_data[i] = [lm.x, lm.y, lm.z]
            
    if results.pose_landmarks:
        for i, idx in enumerate([0, 2, 5, 11, 12, 13, 14]):
            lm = results.pose_landmarks.landmark[idx]
            pose_data[i] = [lm.x, lm.y, lm.z]
        l_hip, r_hip = results.pose_landmarks.landmark[23], results.pose_landmarks.landmark[24]
        pose_data[7] = [(l_hip.x + r_hip.x)/2, (l_hip.y + r_hip.y)/2, (l_hip.z + r_hip.z)/2]
        
    return np.concatenate((rh_data, lh_data, pose_data)), has_hand

def normalize_skeleton_motion(lm):
    return normalize_skeleton(lm)

def apply_logit_mask(logits, static_type, label_groups, inv_map):
    """
    Masks out logits that do not belong to the requested static_type.
    """
    if static_type == "all":
        return torch.softmax(logits, dim=1)[0]
        
    masked_logits = logits.clone()
    for i in range(masked_logits.shape[1]):
        cls_name = inv_map[i]
        cls_group = label_groups.get(cls_name, "unknown")
        if cls_group != static_type:
            masked_logits[0, i] = -1e9
            
    return torch.softmax(masked_logits, dim=1)[0]

# --- STATIC MODES ---

def run_static_image(img_path, threshold=0.70, margin=0.15, static_type="all"):
    model, inv_map, label_groups, device = load_static_model()
    try:
        pil_img = Image.open(img_path)
        pil_img = ImageOps.exif_transpose(pil_img)
        pil_img = pil_img.convert("RGB")
    except Exception as e:
        print(f"Error loading image: {e}")
        return
        
    out_dir = os.path.join(OUTPUTS_DIR, "predict_outputs")
    os.makedirs(out_dir, exist_ok=True)
    base_name = os.path.basename(img_path)
    
    detector = RobustHandDetector()
    raw_landmarks, best_result, final_rgb, method, all_attempts = detector.detect(pil_img)
    
    if raw_landmarks is None:
        print("No hand landmarks detected. Model not run.")
        detector.close()
        return
        
    annotated_img = cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR)
    if best_result.multi_hand_landmarks:
        for hand_landmarks in best_result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(annotated_img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    cv2.imwrite(os.path.join(out_dir, f"static_result_{base_name}"), annotated_img)
    
    processed, h_type = preprocess_static_sample(raw_landmarks, target_frames=1)
    if processed is None:
        print("Preprocessing failed. Skipping.")
        detector.close()
        return
        
    mlp_input = np.expand_dims(processed.flatten(), axis=0)
    tensor = torch.FloatTensor(mlp_input).to(device)
    
    with torch.no_grad():
        logits = model(tensor)
        
    print(f"\nMethod: {method} | Handedness: {h_type}")
    
    # 1. All-Space Prediction (for debugging)
    if static_type != "all":
        all_probs = torch.softmax(logits, dim=1)[0]
        a_prob, a_idx = torch.topk(all_probs, 3)
        print("\nAll-Space Predictions (Before Filtering):")
        for i in range(3):
            print(f"  {i+1}. {inv_map[a_idx[i].item()]} ({a_prob[i].item():.4f})")
            
    # 2. Filtered Prediction
    probs = apply_logit_mask(logits, static_type, label_groups, inv_map)
    top3_prob, top3_idx = torch.topk(probs, 3)
    pred_label = inv_map[top3_idx[0].item()]
    actual_margin = top3_prob[0].item() - top3_prob[1].item()
    
    title = f"\nFiltered Predictions ({static_type}):" if static_type != "all" else "\nTop-3 Predictions:"
    print(title)
    for i in range(3):
        print(f"  {i+1}. {inv_map[top3_idx[i].item()]} ({top3_prob[i].item():.4f})")
        
    if top3_prob[0].item() >= threshold and actual_margin >= margin:
        print(f"\nFinal: {pred_label} (Conf: {top3_prob[0].item():.2f}, Margin: {actual_margin:.2f})")
    else:
        print(f"\nFinal: UNCERTAIN (Req Conf: {threshold:.2f}, Req Margin: {margin:.2f})")
        print(f"  Got Conf: {top3_prob[0].item():.2f}, Margin: {actual_margin:.2f}")
        
    detector.close()

def run_static_npy(npy_path, threshold=0.70, margin=0.15, static_type="all"):
    model, inv_map, label_groups, device = load_static_model()
    try:
        raw_landmarks = np.load(npy_path)
    except Exception as e:
        print(f"Failed to load npy file: {e}")
        return
        
    processed, h_type = preprocess_static_sample(raw_landmarks, target_frames=1)
    if processed is None:
        print("Preprocessing failed.")
        return
        
    mlp_input = np.expand_dims(processed.flatten(), axis=0)
    tensor = torch.FloatTensor(mlp_input).to(device)
    
    with torch.no_grad():
        logits = model(tensor)
        
    print(f"\nHandedness: {h_type}")
    
    if static_type != "all":
        all_probs = torch.softmax(logits, dim=1)[0]
        a_prob, a_idx = torch.topk(all_probs, 3)
        print("\nAll-Space Predictions (Before Filtering):")
        for i in range(3):
            print(f"  {i+1}. {inv_map[a_idx[i].item()]} ({a_prob[i].item():.4f})")
            
    probs = apply_logit_mask(logits, static_type, label_groups, inv_map)
    top3_prob, top3_idx = torch.topk(probs, 3)
    pred_label = inv_map[top3_idx[0].item()]
    actual_margin = top3_prob[0].item() - top3_prob[1].item()
    
    title = f"\nFiltered Predictions ({static_type}):" if static_type != "all" else "\nTop-3 Predictions:"
    print(title)
    for i in range(3):
        print(f"  {i+1}. {inv_map[top3_idx[i].item()]} ({top3_prob[i].item():.4f})")
        
    if top3_prob[0].item() >= threshold and actual_margin >= margin:
        print(f"\nFinal: {pred_label}")
    else:
        print("\nFinal: UNCERTAIN")

def run_static_burst(threshold=0.70, margin=0.15, static_type="all"):
    model, inv_map, label_groups, device = load_static_model()
    cap = cv2.VideoCapture(0)
    
    detector = RobustHandDetector(max_attempts=1)
    
    state = "IDLE"
    burst_frames = []
    burst_start_time = 0
    final_prediction = ""
    
    print(f"Press 'SPACE' to start a static burst capture. Press 'q' to quit. (Mode: {static_type})")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        display = cv2.flip(frame, 1) # Mirror for UI
        
        if state == "IDLE":
            cv2.rectangle(display, (0,0), (640, 40), (0,0,0), -1)
            cv2.putText(display, f"SPACE to Burst ({static_type})", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            if final_prediction:
                cv2.putText(display, f"Last: {final_prediction}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
                
        elif state == "CAPTURING":
            elapsed = time.time() - burst_start_time
            if elapsed < 1.0: 
                burst_frames.append(frame.copy())
                cv2.rectangle(display, (0,0), (640, 40), (0,0,255), -1)
                cv2.putText(display, f"Capturing... {len(burst_frames)} frames", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            else:
                state = "PROCESSING"
                cv2.rectangle(display, (0,0), (640, 40), (0,255,255), -1)
                cv2.putText(display, "Processing multiple frames...", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)
                cv2.imshow('Camera Burst Mode', display)
                cv2.waitKey(1)
                
                valid_probs = []
                
                stride = max(1, len(burst_frames) // 10)
                selected_frames = burst_frames[::stride][:10]
                
                for f in selected_frames:
                    pil_img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                    raw_landmarks, _, _, _, _ = detector.detect(pil_img)
                    if raw_landmarks is not None:
                        processed, _ = preprocess_static_sample(raw_landmarks, target_frames=1)
                        if processed is not None:
                            tensor = torch.FloatTensor(np.expand_dims(processed.flatten(), 0)).to(device)
                            with torch.no_grad():
                                logits = model(tensor)
                                probs = apply_logit_mask(logits, static_type, label_groups, inv_map)
                                valid_probs.append(probs.cpu().numpy())
                                
                if valid_probs:
                    avg_probs = np.mean(valid_probs, axis=0)
                    top3_idx = np.argsort(avg_probs)[::-1][:3]
                    top1_conf = avg_probs[top3_idx[0]]
                    top2_conf = avg_probs[top3_idx[1]]
                    actual_margin = top1_conf - top2_conf
                    pred_label = inv_map[top3_idx[0]]
                    
                    if top1_conf >= threshold and actual_margin >= margin:
                        final_prediction = f"{pred_label} ({top1_conf:.2f})"
                    else:
                        final_prediction = f"UNCERTAIN ({top1_conf:.2f})"
                        
                    print(f"\nBurst Processed {len(valid_probs)} frames.")
                    print(f"Averaged Filtered Top-3 ({static_type}):")
                    for i in range(3):
                        print(f"  {i+1}. {inv_map[top3_idx[i]]} ({avg_probs[top3_idx[i]]:.4f})")
                    print(f"Result: {final_prediction} (Margin: {actual_margin:.2f})")
                else:
                    final_prediction = "No Hands Detected in Burst"
                    
                state, burst_frames = "IDLE", []
                
        cv2.imshow('Camera Burst Mode', display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord(' ') and state == "IDLE":
            state, burst_frames, burst_start_time = "CAPTURING", [], time.time()
            
    cap.release()
    detector.close()
    cv2.destroyAllWindows()


# --- MOTION MODES ---

def run_motion_video(source_path=None, threshold=0.70, margin=0.10, min_valid_frames=8):
    model, class_map, device, temporal_length = load_motion_model()
    
    BUFFER_LENGTH = temporal_length
    EMA_ALPHA = 0.30
    VOTE_WINDOW_SIZE = 10
    HOLD_DURATION = 1.0 
    
    frames_buffer = deque(maxlen=BUFFER_LENGTH)
    imputed_tracker = deque(maxlen=BUFFER_LENGTH) 
    valid_tracker = deque(maxlen=BUFFER_LENGTH)
    
    consecutive_missing = 0
    last_known_lm = None
    
    smoothed_probs = None
    vote_queue = deque(maxlen=VOTE_WINDOW_SIZE)
    
    current_prediction_str = "Waiting for frames..."
    current_confidence = 0.0
    hold_until = 0.0
    
    cap = cv2.VideoCapture(source_path if source_path else 0)
    detector = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        
    print("Starting motion interface. Press 'q' to quit.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = detector.process(image_rgb)
        image_rgb.flags.writeable = True

        lm, has_hand = extract_motion_landmarks(results)
        
        is_imputed = False
        if not has_hand:
            consecutive_missing += 1
            if consecutive_missing <= 3 and last_known_lm is not None:
                lm = last_known_lm
                is_imputed = True
        else:
            consecutive_missing = 0
            last_known_lm = lm

        frames_buffer.append(lm)
        imputed_tracker.append(is_imputed)
        valid_tracker.append(has_hand)
        
        total_imputed = sum(imputed_tracker)
        total_valid = sum(valid_tracker)
        
        if len(frames_buffer) == BUFFER_LENGTH:
            if consecutive_missing > 3:
                current_prediction_str = "Dropout > 3 (Low Quality)"
                smoothed_probs = None
            elif total_valid < min_valid_frames:
                current_prediction_str = "NO RELIABLE HAND MOTION DETECTED"
                smoothed_probs = None
            elif total_imputed > 10:
                current_prediction_str = "Not enough clean frames"
                smoothed_probs = None
            else:
                lm_array = normalize_skeleton_motion(np.array(frames_buffer))
                lm_array = np.expand_dims(np.transpose(np.expand_dims(lm_array, -1), (2, 0, 1, 3)), 0)
                tensor = torch.tensor(lm_array, dtype=torch.float32).to(device)
                
                with torch.no_grad():
                    raw_probs = torch.nn.functional.softmax(model(tensor), dim=1)[0].cpu().numpy()
                
                if smoothed_probs is None:
                    smoothed_probs = raw_probs
                else:
                    smoothed_probs = EMA_ALPHA * raw_probs + (1 - EMA_ALPHA) * smoothed_probs
                
                conf = np.max(smoothed_probs)
                idx = np.argmax(smoothed_probs)
                sorted_probs = np.sort(smoothed_probs)[::-1]
                top_margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]
                pred_class = class_map.get(str(idx), "Unknown")
                
                if conf >= threshold and top_margin >= margin:
                    vote_queue.append(pred_class)
                else:
                    vote_queue.append("UNCERTAIN")
                
                if len(vote_queue) > 0:
                    most_common, count = Counter(vote_queue).most_common(1)[0]
                    
                    if most_common != "UNCERTAIN" and time.time() > hold_until:
                        current_prediction_str = most_common
                        current_confidence = conf
                        hold_until = time.time() + HOLD_DURATION
                    elif time.time() > hold_until:
                        current_prediction_str = "Uncertain"
                        current_confidence = conf

        if source_path is None:
            display_frame = cv2.flip(frame, 1)
        else:
            display_frame = frame.copy()
            
        cv2.rectangle(display_frame, (0,0), (640, 120), (0,0,0), -1)
        
        color = (0, 255, 0) if current_prediction_str not in ["Uncertain", "Waiting for frames...", "Not enough clean frames", "Dropout > 3 (Low Quality)", "NO RELIABLE HAND MOTION DETECTED"] else (0, 255, 255)
        if "clean frames" in current_prediction_str or "Dropout" in current_prediction_str: color = (0, 0, 255)
        if "NO RELIABLE" in current_prediction_str: color = (0, 0, 255)
        
        cv2.putText(display_frame, f"Pred: {current_prediction_str} ({current_confidence:.2f})", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
        
        frame_status = "VALID" if has_hand else ("IMPUTED" if is_imputed else "DROPPED")
        color_status = (0,255,0) if has_hand else ((0,255,255) if is_imputed else (0,0,255))
        
        valid_perc = 100 * total_valid / max(1, len(frames_buffer))
        cv2.putText(display_frame, f"Status: {frame_status} | Buf: {len(frames_buffer)}/64 | Valid: {valid_perc:.0f}%", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_status, 1, cv2.LINE_AA)
        cv2.putText(display_frame, f"Valid Frames: {total_valid}/{min_valid_frames} min | Imputed: {total_imputed}/10 | Missing Streak: {consecutive_missing}/3", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
        cv2.putText(display_frame, f"Model: ST-GCN | Cfg: normalize_skeleton | Vote Queue: {len(vote_queue)}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
        
        cv2.imshow('Motion Predictor (Stabilized)', display_frame)
        
        if cv2.waitKey(10 if source_path is None else 30) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

def run_motion_burst(threshold=0.70, margin=0.10, min_valid_frames=8):
    model, class_map, device, temporal_length = load_motion_model()
    cap = cv2.VideoCapture(0)
    detector = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    
    state = "IDLE"
    burst_landmarks = []
    burst_start_time = 0
    final_prediction = ""
    burst_duration = 2.0 
    
    print("Press 'SPACE' to start a 2-second motion capture. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        display = cv2.flip(frame, 1)
        
        if state == "IDLE":
            cv2.rectangle(display, (0,0), (640, 40), (0,0,0), -1)
            cv2.putText(display, "Press SPACE to Motion Burst", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            if final_prediction:
                cv2.putText(display, f"Last: {final_prediction}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
                
        elif state == "CAPTURING":
            elapsed = time.time() - burst_start_time
            if elapsed < burst_duration:
                cv2.rectangle(display, (0,0), (640, 40), (0,0,255), -1)
                cv2.putText(display, f"Capturing Motion... {elapsed:.1f}/{burst_duration}s", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = detector.process(image_rgb)
                lm, has_hand = extract_motion_landmarks(results)
                
                burst_landmarks.append((lm, has_hand))
            else:
                state = "PROCESSING"
                cv2.rectangle(display, (0,0), (640, 40), (0,255,255), -1)
                cv2.putText(display, "Processing clip...", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)
                cv2.imshow('Motion Burst Mode', display)
                cv2.waitKey(1)
                
                clean_lms = []
                for i, (lm, has_hand) in enumerate(burst_landmarks):
                    if has_hand:
                        clean_lms.append(lm)
                    else:
                        prev_valid = None
                        for j in range(i-1, -1, -1):
                            if burst_landmarks[j][1]:
                                prev_valid = burst_landmarks[j][0]
                                break
                        next_valid = None
                        for j in range(i+1, len(burst_landmarks)):
                            if burst_landmarks[j][1]:
                                next_valid = burst_landmarks[j][0]
                                break
                                
                        if prev_valid is not None and next_valid is not None:
                            clean_lms.append((prev_valid + next_valid) / 2.0)
                        elif prev_valid is not None:
                            clean_lms.append(prev_valid)
                        elif next_valid is not None:
                            clean_lms.append(next_valid)
                        else:
                            clean_lms.append(lm) 
                            
                T = len(clean_lms)
                valid_count = sum(1 for _, has_hand in burst_landmarks if has_hand)
                if T == 0:
                    final_prediction = "No frames captured."
                elif valid_count < min_valid_frames:
                    final_prediction = "NO RELIABLE HAND MOTION DETECTED"
                    print(f"\nBurst rejected: only {valid_count}/{min_valid_frames} valid hand frames.")
                else:
                    lm_np = np.array(clean_lms)
                    if T < temporal_length:
                        pad = np.zeros((temporal_length - T, 50, 3))
                        lm_np = np.concatenate((lm_np, pad), axis=0)
                    elif T > temporal_length:
                        indices = np.linspace(0, T-1, temporal_length, dtype=int)
                        lm_np = lm_np[indices]
                        
                    lm_norm = normalize_skeleton_motion(lm_np) 
                    lm_final = np.expand_dims(np.expand_dims(lm_norm, -1), 0) 
                    lm_final = np.transpose(lm_final, (0, 3, 1, 2, 4)) 
                    
                    tensor = torch.tensor(lm_final, dtype=torch.float32).to(device)
                    with torch.no_grad():
                        probs = torch.nn.functional.softmax(model(tensor), dim=1)[0]
                    top3_prob, top3_idx = torch.topk(probs, 3)
                    top1_conf = top3_prob[0].item()
                    top2_conf = top3_prob[1].item()
                    top_margin = top1_conf - top2_conf
                    
                    if top1_conf >= threshold and top_margin >= margin:
                        final_prediction = f"{class_map.get(str(top3_idx[0].item()), 'Unknown')} ({top1_conf:.2f})"
                    else:
                        final_prediction = f"UNCERTAIN ({top1_conf:.2f})"
                    print(f"\nBurst Clip Captured ({T} frames, {valid_count} valid, resampled to {temporal_length}).")
                    print(f"Prediction: {final_prediction} | Margin: {top_margin:.2f}")
                    
                state = "IDLE"
                burst_landmarks = []
                
        cv2.imshow('Motion Burst Mode', display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord(' ') and state == "IDLE":
            state = "CAPTURING"
            burst_landmarks = []
            burst_start_time = time.time()

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Unified Sign Language Prediction Interface")
    parser.add_argument("--mode", type=str, choices=["static-image", "static-burst", "static-npy", "motion-video", "motion-burst"], required=True, help="Inference mode")
    parser.add_argument("--source", type=str, default=None, help="Path to input file")
    parser.add_argument("--threshold", type=float, default=0.70, help="Confidence threshold")
    parser.add_argument("--margin", type=float, default=0.15, help="Top1 - Top2 margin threshold for static model")
    parser.add_argument("--static-type", type=str, choices=["all", "alphabet", "number", "word_action"], default="all", help="Group-aware static filtering")
    args = parser.parse_args()

    if args.mode == "static-image":
        if not args.source: print("Error: --source is required for static-image")
        else: run_static_image(args.source, args.threshold, args.margin, args.static_type)
    elif args.mode == "static-burst":
        run_static_burst(args.threshold, args.margin, args.static_type)
    elif args.mode == "static-npy":
        if not args.source: print("Error: --source is required for static-npy")
        else: run_static_npy(args.source, args.threshold, args.margin, args.static_type)
    elif args.mode == "motion-video":
        run_motion_video(args.source, args.threshold, args.margin)
    elif args.mode == "motion-burst":
        run_motion_burst(args.threshold, args.margin)

if __name__ == "__main__":
    main()
