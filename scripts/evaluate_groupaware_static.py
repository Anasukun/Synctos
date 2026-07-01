import os
import csv
import json
import torch
import numpy as np
import cv2
from PIL import Image, ImageOps
from tqdm import tqdm
from sklearn.metrics import f1_score
from collections import defaultdict

import sys
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
from scripts.static_preprocessing import preprocess_static_sample
from scripts.robust_hand_detector import RobustHandDetector
from scripts.train_static_mlp import StaticMLP

MANIFEST_PATH = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\static_real_validation_manifest.csv"
CKPT_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\checkpoints\static_mlp_robusthands_v2"
LABEL_GROUPS_PATH = r"C:\Users\anasa\OneDrive\Desktop\synctos\configs\static_label_groups.json"
CLASS_MAP_PATH = os.path.join(CKPT_DIR, "static_class_map.json")
FEATURE_CFG_PATH = os.path.join(CKPT_DIR, "robust_static_feature_config.json")
MODEL_PATH = os.path.join(CKPT_DIR, "static_mlp_best.pth")

CONF_THRESHOLD = 0.70
MARGIN_THRESHOLD = 0.15

MODES = ["all", "alphabet", "number", "word_action"]

def load_model():
    with open(CLASS_MAP_PATH, "r") as f:
        class_map = json.load(f)
    inv_map = {v: k for k, v in class_map.items()}
    
    in_channels = 4
    if os.path.exists(FEATURE_CFG_PATH):
        with open(FEATURE_CFG_PATH, "r") as f:
            in_channels = json.load(f).get("input_channels", 4)
            
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StaticMLP(input_dim=50*in_channels, num_classes=len(class_map)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model, class_map, inv_map, device

def apply_logit_mask(logits, static_type, label_groups, inv_map):
    if static_type == "all":
        return torch.softmax(logits, dim=1)[0].cpu().numpy()
        
    masked_logits = logits.clone()
    for i in range(masked_logits.shape[1]):
        cls_name = inv_map[i]
        cls_group = label_groups.get(cls_name, "unknown")
        if cls_group != static_type:
            masked_logits[0, i] = -1e9
            
    return torch.softmax(masked_logits, dim=1)[0].cpu().numpy()

def init_metrics():
    return {
        "total": 0,
        "valid_ground_truth_in_mode": 0, # How many actually belong to this mode (if not 'all')
        "top1_correct": 0,
        "top3_correct": 0,
        "uncertain": 0,
        "confident_wrong": 0,
        "cross_group_mistakes": 0,
        "y_true": [],
        "y_pred": [],
        "confusion_pairs": defaultdict(int),
        "examples": []
    }

def main():
    model, class_map, inv_map, device = load_model()
    detector = RobustHandDetector()
    
    with open(LABEL_GROUPS_PATH, "r") as f:
        label_groups = json.load(f)
        
    samples = []
    with open(MANIFEST_PATH, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            samples.append(row) # [img_path, true_label, group]
                
    print(f"Evaluating all {len(samples)} images across {len(MODES)} modes simultaneously...")
    
    results = {mode: init_metrics() for mode in MODES}
    
    for row in tqdm(samples):
        img_path, true_label, true_group = row
        true_idx = class_map[true_label]
        
        try:
            pil_img = Image.open(img_path)
            pil_img = ImageOps.exif_transpose(pil_img)
            pil_img = pil_img.convert("RGB")
        except Exception:
            continue
            
        raw_landmarks, _, _, _, _ = detector.detect(pil_img)
        if raw_landmarks is None:
            continue
            
        processed, _ = preprocess_static_sample(raw_landmarks, target_frames=1)
        if processed is None:
            continue
            
        mlp_input = np.expand_dims(processed.flatten(), axis=0)
        tensor = torch.FloatTensor(mlp_input).to(device)
        
        with torch.no_grad():
            logits = model(tensor)
            
        for mode in MODES:
            probs = apply_logit_mask(logits, mode, label_groups, inv_map)
            top3_idx = np.argsort(probs)[::-1][:3]
            top1_conf = probs[top3_idx[0]]
            margin = top1_conf - probs[top3_idx[1]]
            pred_label = inv_map[top3_idx[0]]
            pred_group = label_groups.get(pred_label, "unknown")
            
            # Re-map true_group to match label_groups.json keys if needed
            # The manifest has "static_word" instead of "word_action"
            norm_true_group = "word_action" if true_group == "static_word" else true_group
            
            r = results[mode]
            r["total"] += 1
            if mode == "all" or mode == norm_true_group:
                r["valid_ground_truth_in_mode"] += 1
                r["y_true"].append(true_idx)
                
            if top1_conf >= CONF_THRESHOLD and margin >= MARGIN_THRESHOLD:
                # Accepted prediction
                if mode == "all" or mode == norm_true_group:
                    r["y_pred"].append(top3_idx[0])
                
                if pred_label == true_label:
                    if mode == "all" or mode == norm_true_group:
                        r["top1_correct"] += 1
                else:
                    if mode == "all" or mode == norm_true_group:
                        r["confident_wrong"] += 1
                        r["confusion_pairs"][f"{true_label}->{pred_label}"] += 1
                        
                    # Check for cross-group mistakes
                    if pred_group != norm_true_group:
                        r["cross_group_mistakes"] += 1
                        
                    if len(r["examples"]) < 5:
                        top3_str = ", ".join([f"{inv_map[i]} ({probs[i]:.2f})" for i in top3_idx])
                        r["examples"].append(f"True: {true_label} -> Pred: {pred_label} (Top3: [{top3_str}])")
            else:
                # Uncertain
                r["uncertain"] += 1
                if mode == "all" or mode == norm_true_group:
                    r["y_pred"].append(-1)
                    
            if mode == "all" or mode == norm_true_group:
                if true_idx in top3_idx:
                    r["top3_correct"] += 1

    detector.close()
    
    # Generate Report
    print("\n\n" + "="*70)
    print("FINAL GROUP-AWARE VALIDATION REPORT")
    print("="*70)
    
    for mode in MODES:
        r = results[mode]
        t = max(1, r["total"])
        v = max(1, r["valid_ground_truth_in_mode"])
        
        valid_idx = [i for i, p in enumerate(r["y_pred"]) if p != -1]
        y_true_valid = [r["y_true"][i] for i in valid_idx]
        y_pred_valid = [r["y_pred"][i] for i in valid_idx]
        if len(valid_idx) > 0:
            f1 = f1_score(y_true_valid, y_pred_valid, average="macro")
        else:
            f1 = 0.0
            
        print(f"\n[{mode.upper()} MODE]")
        print(f"  Total Images Processed: {t}")
        print(f"  Valid target images for this mode: {r['valid_ground_truth_in_mode']}")
        
        if r["valid_ground_truth_in_mode"] > 0:
            print(f"  Top-1 Accuracy: {r['top1_correct']/v*100:.2f}%")
            print(f"  Top-3 Accuracy: {r['top3_correct']/v*100:.2f}%")
            print(f"  Macro F1 (Accepted): {f1:.4f}")
            
        print(f"  Uncertain Rate (across all images): {r['uncertain']/t*100:.2f}%")
        print(f"  Confident Wrong Rate (for valid targets): {r['confident_wrong']/v*100:.2f}%")
        print(f"  Cross-Group Mistakes: {r['cross_group_mistakes']} (Must be 0 for specific groups!)")
        
        if r["confusion_pairs"]:
            print("  Top Confusion Pairs:")
            for pair, count in sorted(r["confusion_pairs"].items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"    - {pair}: {count}")
                
        if r["examples"]:
            print("  Failure Examples (Top 5):")
            for ex in r["examples"]:
                print(f"    - {ex}")

if __name__ == "__main__":
    main()
