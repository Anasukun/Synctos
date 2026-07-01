import os
import csv
import json
import torch
import numpy as np
import cv2
from PIL import Image, ImageOps
from tqdm import tqdm
from sklearn.metrics import f1_score

# Local imports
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

def main():
    model, class_map, inv_map, device = load_model()
    detector = RobustHandDetector()
    
    with open(LABEL_GROUPS_PATH, "r") as f:
        label_groups = json.load(f)
        
    # Read manifest and filter for word_action
    samples = []
    with open(MANIFEST_PATH, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if row[2] == "static_word":
                samples.append(row)
                
    print(f"Evaluating {len(samples)} word/action images...")
    
    results = {
        "all": {"total": 0, "top1_correct": 0, "top3_correct": 0, "uncertain": 0, "word_to_letter_errs": 0, "y_true": [], "y_pred": [], "examples": []},
        "word_action": {"total": 0, "top1_correct": 0, "top3_correct": 0, "uncertain": 0, "word_to_letter_errs": 0, "y_true": [], "y_pred": [], "examples": []}
    }
    
    for row in tqdm(samples):
        img_path, true_label, group = row
        true_idx = class_map[true_label]
        
        try:
            pil_img = Image.open(img_path)
            pil_img = ImageOps.exif_transpose(pil_img)
            pil_img = pil_img.convert("RGB")
        except Exception:
            continue
            
        raw_landmarks, best_result, final_rgb, method, _ = detector.detect(pil_img)
        if raw_landmarks is None:
            continue
            
        processed, _ = preprocess_static_sample(raw_landmarks, target_frames=1)
        if processed is None:
            continue
            
        mlp_input = np.expand_dims(processed.flatten(), axis=0)
        tensor = torch.FloatTensor(mlp_input).to(device)
        
        with torch.no_grad():
            logits = model(tensor)
            
        # PASS A: All space
        probs_all = apply_logit_mask(logits, "all", label_groups, inv_map)
        top3_idx_a = np.argsort(probs_all)[::-1][:3]
        top1_conf_a = probs_all[top3_idx_a[0]]
        margin_a = top1_conf_a - probs_all[top3_idx_a[1]]
        pred_a = inv_map[top3_idx_a[0]]
        
        results["all"]["total"] += 1
        results["all"]["y_true"].append(true_idx)
        
        if top1_conf_a >= CONF_THRESHOLD and margin_a >= MARGIN_THRESHOLD:
            results["all"]["y_pred"].append(top3_idx_a[0])
            if pred_a == true_label:
                results["all"]["top1_correct"] += 1
            else:
                if label_groups.get(pred_a, "") == "alphabet":
                    results["all"]["word_to_letter_errs"] += 1
        else:
            results["all"]["uncertain"] += 1
            results["all"]["y_pred"].append(-1) # uncertain
            
        if true_idx in top3_idx_a:
            results["all"]["top3_correct"] += 1
            
        if len(results["all"]["examples"]) < 3 and pred_a != true_label:
            results["all"]["examples"].append(f"True: {true_label} -> Pred: {pred_a} (Conf: {top1_conf_a:.2f}, Margin: {margin_a:.2f})")
            
        # PASS B: word_action filtered
        probs_b = apply_logit_mask(logits, "word_action", label_groups, inv_map)
        top3_idx_b = np.argsort(probs_b)[::-1][:3]
        top1_conf_b = probs_b[top3_idx_b[0]]
        margin_b = top1_conf_b - probs_b[top3_idx_b[1]]
        pred_b = inv_map[top3_idx_b[0]]
        
        results["word_action"]["total"] += 1
        results["word_action"]["y_true"].append(true_idx)
        
        if top1_conf_b >= CONF_THRESHOLD and margin_b >= MARGIN_THRESHOLD:
            results["word_action"]["y_pred"].append(top3_idx_b[0])
            if pred_b == true_label:
                results["word_action"]["top1_correct"] += 1
            else:
                if label_groups.get(pred_b, "") == "alphabet":
                    results["word_action"]["word_to_letter_errs"] += 1
        else:
            results["word_action"]["uncertain"] += 1
            results["word_action"]["y_pred"].append(-1)
            
        if true_idx in top3_idx_b:
            results["word_action"]["top3_correct"] += 1
            
        if len(results["word_action"]["examples"]) < 3 and pred_b != true_label:
            results["word_action"]["examples"].append(f"True: {true_label} -> Pred: {pred_b} (Conf: {top1_conf_b:.2f}, Margin: {margin_b:.2f})")
            
    detector.close()
    
    # Generate Report
    print("\n\n" + "="*50)
    print("GROUP-AWARE VALIDATION REPORT (Word/Action Signs)")
    print("="*50)
    
    for mode in ["all", "word_action"]:
        r = results[mode]
        t = max(1, r["total"])
        
        # Calculate macro F1 (ignoring uncertains -1)
        valid_idx = [i for i, p in enumerate(r["y_pred"]) if p != -1]
        y_true_valid = [r["y_true"][i] for i in valid_idx]
        y_pred_valid = [r["y_pred"][i] for i in valid_idx]
        if len(valid_idx) > 0:
            f1 = f1_score(y_true_valid, y_pred_valid, average="macro")
        else:
            f1 = 0.0
            
        print(f"\n--- PASS: {mode.upper()} LABEL SPACE ---")
        print(f"Total Evaluated: {t}")
        print(f"Top-1 Accuracy: {r['top1_correct']/t*100:.2f}%")
        print(f"Top-3 Accuracy: {r['top3_correct']/t*100:.2f}%")
        print(f"Macro F1 Score (Accepted): {f1:.4f}")
        print(f"Uncertain Rate: {r['uncertain']/t*100:.2f}%")
        print(f"Word-to-Letter Errors: {r['word_to_letter_errs']}")
        
        if r["examples"]:
            print("Examples of failures/uncertainties:")
            for ex in r["examples"]:
                print(f"  {ex}")

if __name__ == "__main__":
    main()
