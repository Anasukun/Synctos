import os
import cv2
import json
import torch
import numpy as np
import shutil
import mediapipe as mp
from PIL import Image, ImageOps
from collections import defaultdict

# Setup Paths
import sys
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")

from scripts.static_preprocessing import preprocess_static_sample
from scripts.train_static_mlp import StaticMLP
from scripts.robust_hand_detector import RobustHandDetector

OUTPUTS_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs"
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")
MODEL_DIR = os.path.join(CKPT_DIR, "static_mlp_robusthands_v2")
CLASS_MAP_PATH = os.path.join(MODEL_DIR, "static_class_map.json")
CONFIG_PATH = os.path.join(MODEL_DIR, "robust_static_feature_config.json")
VALIDATION_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\static_image_validation"
RESULTS_DIR = os.path.join(OUTPUTS_DIR, "validation_tests")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def main():
    if not os.path.exists(VALIDATION_DIR):
        print(f"Validation directory {VALIDATION_DIR} not found.")
        return
        
    with open(CLASS_MAP_PATH, 'r') as f:
        class_map = json.load(f)
    inv_map = {v: k for k, v in class_map.items()}
    num_classes = len(class_map)
    
    in_channels = 4
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, 'r') as f:
            in_channels = json.load(f).get("input_channels", 4)
            
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = os.path.join(MODEL_DIR, "static_mlp_best.pth")
    model = StaticMLP(input_dim=50*in_channels, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Metrics
    total_images = 0
    failed_detections = 0
    original_pass_success = 0
    rescue_pass_success = 0
    
    top1_correct = 0
    top3_correct = 0
    low_confidence_cases = 0
    confusion_matrix = defaultdict(lambda: defaultdict(int))
    class_totals = defaultdict(int)
    class_correct = defaultdict(int)
    class_original_success = defaultdict(int)
    class_rescue_success = defaultdict(int)
    
    threshold = 0.70
    
    detector = RobustHandDetector()
        
    for cls_name in os.listdir(VALIDATION_DIR):
        cls_dir = os.path.join(VALIDATION_DIR, cls_name)
        if not os.path.isdir(cls_dir): continue
        
        for img_name in os.listdir(cls_dir):
            if not img_name.lower().endswith(('.jpg', '.png')): continue
            
            img_path = os.path.join(cls_dir, img_name)
            total_images += 1
            class_totals[cls_name] += 1
            
            base_name = f"{cls_name}_{img_name}"
            
            try:
                pil_img = Image.open(img_path)
                pil_img = ImageOps.exif_transpose(pil_img)
                pil_img = pil_img.convert("RGB")
            except Exception as e:
                print(f"Failed to load {img_path}: {e}")
                continue
            
            raw_landmarks, best_result, final_rgb, method, all_attempts = detector.detect(pil_img)
            
            annotated_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR) if final_rgb is None else cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR)
            
            cv2.imwrite(os.path.join(RESULTS_DIR, f"input_{base_name}"), cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR))
            
            if raw_landmarks is None:
                failed_detections += 1
                cv2.imwrite(os.path.join(RESULTS_DIR, f"failed_detection_{base_name}"), annotated_img)
                with open(os.path.join(RESULTS_DIR, f"result_{base_name}.txt"), "w") as f:
                    f.write(f"Expected: {cls_name}\nStatus: FAILED TO DETECT LANDMARKS.\n")
                continue
                
            processed, h_type = preprocess_static_sample(raw_landmarks, target_frames=1)
            if processed is None:
                failed_detections += 1
                continue
                
            if method == "Original":
                original_pass_success += 1
                class_original_success[cls_name] += 1
            else:
                rescue_pass_success += 1
                class_rescue_success[cls_name] += 1
                
            if best_result.multi_hand_landmarks:
                for hand_landmarks in best_result.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(annotated_img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
            cv2.imwrite(os.path.join(RESULTS_DIR, f"debug_{base_name}"), annotated_img)
            np.save(os.path.join(RESULTS_DIR, f"landmarks_{base_name}.npy"), processed)
            
            mlp_input = processed.flatten()
            input_tensor = torch.FloatTensor(np.expand_dims(mlp_input, 0)).to(device)
            
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.softmax(outputs, dim=1)[0]
                
            top3_prob, top3_idx = torch.topk(probs, 3)
            top_1_pred = inv_map[top3_idx[0].item()]
            top_1_conf = top3_prob[0].item()
            
            is_low_conf = top_1_conf < threshold
            if is_low_conf:
                low_confidence_cases += 1
                final_pred = "uncertain"
            else:
                final_pred = top_1_pred
            
            top3_preds = [inv_map[top3_idx[i].item()] for i in range(3)]
            
            if final_pred == cls_name:
                top1_correct += 1
                class_correct[cls_name] += 1
                
            if cls_name in top3_preds:
                top3_correct += 1
                
            confusion_matrix[cls_name][final_pred] += 1
            
            with open(os.path.join(RESULTS_DIR, f"result_{base_name}.txt"), "w") as f:
                f.write(f"Expected: {cls_name}\nDetection Method: {method}\nHandedness: {h_type}\nTop-3:\n")
                for i in range(3):
                    f.write(f"  {i+1}. {top3_preds[i]} ({top3_prob[i].item():.4f})\n")
                f.write(f"Final Predicted Class: {final_pred}\n")
                
    detector.close()
                    
    # Generate Batch Report
    detection_success = total_images - failed_detections
    report_lines = []
    report_lines.append("# Robust Static Batch Evaluation Report")
    report_lines.append(f"**Total Images Tested:** {total_images}")
    report_lines.append(f"**Baseline Detection Rate (Original Only):** {original_pass_success/total_images*100:.2f}% ({original_pass_success}/{total_images})")
    report_lines.append(f"**Robust Detection Rate (After Rescue):** {detection_success/total_images*100:.2f}% ({detection_success}/{total_images})")
    report_lines.append(f"**Failed Landmark Detection Rate:** {failed_detections/total_images*100:.2f}% ({failed_detections}/{total_images})")
    
    if detection_success > 0:
        report_lines.append(f"\n**Top-1 Accuracy (on valid detected):** {top1_correct/detection_success*100:.2f}%")
        report_lines.append(f"**Top-3 Accuracy (on valid detected):** {top3_correct/detection_success*100:.2f}%")
        report_lines.append(f"**Low Confidence Cases (<{threshold}):** {low_confidence_cases} cases")
        
        report_lines.append("\n## Per-Class Detection & Rescue Rates")
        report_lines.append("| Class | Total | Baseline Detected | Rescued | Total Detected | Success Rate |")
        report_lines.append("|---|---|---|---|---|---|")
        for cls in sorted(class_totals.keys()):
            tot = class_totals[cls]
            base = class_original_success[cls]
            resc = class_rescue_success[cls]
            detected_for_cls = base + resc
            rate = (detected_for_cls / tot) * 100
            report_lines.append(f"| {cls} | {tot} | {base} | {resc} | {detected_for_cls} | {rate:.2f}% |")

        report_lines.append("\n## Per-Class Classification Accuracy (Top-1)")
        for cls in sorted(class_totals.keys()):
            detected_for_cls = class_original_success[cls] + class_rescue_success[cls]
            if detected_for_cls > 0:
                acc = class_correct[cls] / detected_for_cls * 100
                report_lines.append(f"- **{cls}**: {acc:.2f}% ({class_correct[cls]}/{detected_for_cls})")
            else:
                report_lines.append(f"- **{cls}**: N/A (0 detected)")
                
        report_lines.append("\n## Confusion Matrix (True Class -> Predicted Class)")
        for true_cls in sorted(confusion_matrix.keys()):
            preds = confusion_matrix[true_cls]
            preds_str = ", ".join([f"{k}: {v}" for k, v in preds.items()])
            report_lines.append(f"- **{true_cls}** -> {preds_str}")
            
    report_path = os.path.join(OUTPUTS_DIR, "reports", "robust_static_batch_evaluation.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
        
    print(f"Batch evaluation complete. Report saved to {report_path}")

if __name__ == "__main__":
    main()
