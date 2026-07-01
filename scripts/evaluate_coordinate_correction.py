import os
import json
import torch
import numpy as np
from PIL import Image, ImageOps
from collections import defaultdict

import sys
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
from scripts.static_preprocessing import preprocess_static_sample
from scripts.train_static_mlp import StaticMLP
from scripts.robust_hand_detector import RobustHandDetector

OUTPUTS_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs"
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")
MODEL_DIR = os.path.join(CKPT_DIR, "static_mlp_clean_v1")
CLASS_MAP_PATH = os.path.join(MODEL_DIR, "static_class_map.json")
CONFIG_PATH = os.path.join(MODEL_DIR, "static_feature_config.json")
VALIDATION_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\static_image_validation"

def load_model():
    with open(CLASS_MAP_PATH, 'r') as f:
        class_map = json.load(f)
    inv_map = {v: k for k, v in class_map.items()}
    
    in_channels = 4
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, 'r') as f:
            in_channels = json.load(f).get("input_channels", 4)
            
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StaticMLP(input_dim=50*in_channels, num_classes=len(class_map)).to(device)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "static_mlp_best.pth"), map_location=device))
    model.eval()
    
    return model, inv_map, device

def evaluate_version(model, inv_map, device, version_name, apply_correction):
    detector = RobustHandDetector()
    total_images = 0
    top1_correct = 0
    top3_correct = 0
    failed_detections = 0
    
    class_totals = defaultdict(int)
    class_correct = defaultdict(int)
    confusion_matrix = defaultdict(lambda: defaultdict(int))
    
    for cls_name in os.listdir(VALIDATION_DIR):
        cls_dir = os.path.join(VALIDATION_DIR, cls_name)
        if not os.path.isdir(cls_dir): continue
        
        for img_name in os.listdir(cls_dir):
            if not img_name.lower().endswith(('.jpg', '.png')): continue
            
            img_path = os.path.join(cls_dir, img_name)
            total_images += 1
            class_totals[cls_name] += 1
            
            try:
                pil_img = Image.open(img_path)
                pil_img = ImageOps.exif_transpose(pil_img)
                pil_img = pil_img.convert("RGB")
            except:
                continue
                
            raw_landmarks, best_result, final_rgb, method, _ = detector.detect(pil_img, apply_correction=apply_correction)
            
            if raw_landmarks is None:
                failed_detections += 1
                continue
                
            # Full canonical preprocessing
            processed, h_type = preprocess_static_sample(raw_landmarks, target_frames=1)
            if processed is None:
                failed_detections += 1
                continue
                
            mlp_input = processed.flatten()
            input_tensor = torch.FloatTensor(np.expand_dims(mlp_input, 0)).to(device)
            
            with torch.no_grad():
                probs = torch.softmax(model(input_tensor), dim=1)[0]
                
            top3_prob, top3_idx = torch.topk(probs, 3)
            final_pred = inv_map[top3_idx[0].item()]
            
            if final_pred == cls_name:
                top1_correct += 1
                class_correct[cls_name] += 1
                
            if cls_name in [inv_map[top3_idx[i].item()] for i in range(3)]:
                top3_correct += 1
                
            confusion_matrix[cls_name][final_pred] += 1
            
    detector.close()
    
    detected = total_images - failed_detections
    acc1 = (top1_correct / detected * 100) if detected > 0 else 0
    acc3 = (top3_correct / detected * 100) if detected > 0 else 0
    
    return {
        "version": version_name,
        "total": total_images,
        "detected": detected,
        "acc1": acc1,
        "acc3": acc3,
        "class_totals": class_totals,
        "class_correct": class_correct,
        "confusion": confusion_matrix
    }

def generate_report(res_a, res_c):
    lines = []
    lines.append("# RobustHandDetector Alignment Audit")
    
    lines.append("\n## High-Level Comparison")
    lines.append("| Version | Detection Rate | Top-1 Accuracy | Top-3 Accuracy |")
    lines.append("|---|---|---|---|")
    lines.append(f"| Version A (No Correction) | {res_a['detected']/res_a['total']*100:.2f}% | {res_a['acc1']:.2f}% | {res_a['acc3']:.2f}% |")
    lines.append(f"| Version C (Corrected + Full Canonical) | {res_c['detected']/res_c['total']*100:.2f}% | {res_c['acc1']:.2f}% | {res_c['acc3']:.2f}% |")
    
    lines.append("\n## Per-Class Top-1 Accuracy (Version C)")
    for cls in sorted(res_c['class_totals'].keys()):
        tot = res_c['class_totals'][cls]
        cor = res_c['class_correct'][cls]
        acc = (cor / tot * 100) if tot > 0 else 0
        lines.append(f"- **{cls}**: {acc:.2f}% ({cor}/{tot})")
        
    lines.append("\n## Confusion Matrix (Version C: True -> Pred)")
    for true_cls in sorted(res_c['confusion'].keys()):
        preds = res_c['confusion'][true_cls]
        preds_str = ", ".join([f"{k}: {v}" for k, v in preds.items()])
        lines.append(f"- **{true_cls}** -> {preds_str}")
        
    report_path = os.path.join(OUTPUTS_DIR, "reports", "alignment_audit_report.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Report saved to {report_path}")

def main():
    model, inv_map, device = load_model()
    
    print("Evaluating Version A (No Coordinate Correction)...")
    res_a = evaluate_version(model, inv_map, device, "Version A", apply_correction=False)
    
    print("Evaluating Version C (Coordinate Correction + Full Canonical)...")
    res_c = evaluate_version(model, inv_map, device, "Version C", apply_correction=True)
    
    generate_report(res_a, res_c)

if __name__ == "__main__":
    main()
