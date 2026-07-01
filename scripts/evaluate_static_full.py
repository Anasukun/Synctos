import os
import csv
import json
import torch
import numpy as np
import cv2
from PIL import Image, ImageOps
import mediapipe as mp
from collections import defaultdict
from tqdm import tqdm
import shutil

# Local imports
import sys
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
from scripts.static_preprocessing import preprocess_static_sample
from scripts.robust_hand_detector import RobustHandDetector, process_hands_to_tensor
from scripts.train_static_mlp import StaticMLP

MANIFEST_PATH = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\static_real_validation_manifest.csv"
CKPT_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\checkpoints\static_mlp_robusthands_v2"
FAILURE_BANK_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\failure_bank\static"
LABEL_GROUPS_PATH = os.path.join(CKPT_DIR, "label_groups.json")
CLASS_MAP_PATH = os.path.join(CKPT_DIR, "static_class_map.json")
FEATURE_CFG_PATH = os.path.join(CKPT_DIR, "robust_static_feature_config.json")
MODEL_PATH = os.path.join(CKPT_DIR, "static_mlp_best.pth")

CONF_THRESHOLD = 0.70
MARGINS = [0.10, 0.15, 0.20]
DEFAULT_MARGIN = 0.15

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

def get_predictions(model, tensor_input):
    with torch.no_grad():
        probs = torch.softmax(model(tensor_input), dim=1)[0].cpu().numpy()
    
    top3_idx = np.argsort(probs)[::-1][:3]
    top3_probs = probs[top3_idx]
    
    return top3_idx, top3_probs

def main():
    if os.path.exists(FAILURE_BANK_DIR):
        shutil.rmtree(FAILURE_BANK_DIR)
    os.makedirs(FAILURE_BANK_DIR, exist_ok=True)
    
    model, class_map, inv_map, device = load_model()
    detector = RobustHandDetector()
    
    with open(LABEL_GROUPS_PATH, "r") as f:
        label_groups = json.load(f)
        
    with open(MANIFEST_PATH, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        samples = list(reader)
        
    print(f"Evaluating {len(samples)} images...")
    
    # Store results for different margins
    results_by_margin = {m: {"total": 0, "accepted_correct": 0, "accepted_wrong": 0, "uncertain": 0, "no_detect": 0, "confusions": defaultdict(int), "class_correct": defaultdict(int), "class_total": defaultdict(int)} for m in MARGINS}
    
    # Process images
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    
    for row in tqdm(samples):
        img_path, true_label, group = row
        true_idx = class_map[true_label]
        
        for m in MARGINS:
            results_by_margin[m]["total"] += 1
            results_by_margin[m]["class_total"][true_label] += 1
            
        try:
            pil_img = Image.open(img_path)
            pil_img = ImageOps.exif_transpose(pil_img)
            pil_img = pil_img.convert("RGB")
        except Exception:
            for m in MARGINS:
                results_by_margin[m]["no_detect"] += 1
            continue
            
        raw_landmarks, best_result, final_rgb, method, _ = detector.detect(pil_img)
        
        pred_label = "NO_DETECT"
        is_correct = False
        top3_info = []
        margin = 0.0
        
        if raw_landmarks is None:
            for m in MARGINS:
                results_by_margin[m]["no_detect"] += 1
            is_correct = False
            pred_label = "NO_DETECT"
            processed_input = None
        else:
            processed, _ = preprocess_static_sample(raw_landmarks, target_frames=1)
            if processed is None:
                for m in MARGINS:
                    results_by_margin[m]["no_detect"] += 1
                is_correct = False
                pred_label = "PREPROCESS_FAIL"
            else:
                mlp_input = np.expand_dims(processed.flatten(), axis=0)
                tensor = torch.FloatTensor(mlp_input).to(device)
                
                top3_idx, top3_probs = get_predictions(model, tensor)
                
                top1_conf = float(top3_probs[0])
                top2_conf = float(top3_probs[1])
                margin = top1_conf - top2_conf
                
                top3_info = [{"label": inv_map[idx], "conf": float(prob)} for idx, prob in zip(top3_idx, top3_probs)]
                
                for m in MARGINS:
                    # Apply thresholding
                    if top1_conf >= CONF_THRESHOLD and margin >= m:
                        pred = inv_map[top3_idx[0]]
                        if pred == true_label:
                            results_by_margin[m]["accepted_correct"] += 1
                            results_by_margin[m]["class_correct"][true_label] += 1
                        else:
                            results_by_margin[m]["accepted_wrong"] += 1
                            results_by_margin[m]["confusions"][f"{true_label}->{pred}"] += 1
                    else:
                        results_by_margin[m]["uncertain"] += 1
                        
                # Determine baseline status for failure banking (using DEFAULT_MARGIN)
                if top1_conf >= CONF_THRESHOLD and margin >= DEFAULT_MARGIN:
                    pred_label = inv_map[top3_idx[0]]
                    is_correct = (pred_label == true_label)
                else:
                    pred_label = "UNCERTAIN"
                    is_correct = False

        # --- FAILURE LOGGING FOR DEFAULT MARGIN ---
        if not is_correct:
            fail_folder = os.path.join(FAILURE_BANK_DIR, f"expected_{true_label}_predicted_{pred_label}")
            os.makedirs(fail_folder, exist_ok=True)
            
            base_name = os.path.basename(img_path)
            name_no_ext = os.path.splitext(base_name)[0]
            
            # Save original
            orig_save = os.path.join(fail_folder, f"{name_no_ext}_orig.jpg")
            pil_img.save(orig_save)
            
            # Save annotated if detected
            if raw_landmarks is not None and best_result and best_result.multi_hand_landmarks:
                annotated = cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR)
                for hand_landmarks in best_result.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(annotated, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                cv2.imwrite(os.path.join(fail_folder, f"{name_no_ext}_annotated.jpg"), annotated)
                
            # Save JSON metadata
            meta = {
                "expected": true_label,
                "predicted": pred_label,
                "top3": top3_info,
                "margin": margin,
                "method_used": method,
                "group": group
            }
            with open(os.path.join(fail_folder, f"{name_no_ext}_meta.json"), "w") as f:
                json.dump(meta, f, indent=4)
                
    detector.close()
    
    # Generate Report
    print("\n\n" + "="*50)
    print("STATIC PIPELINE EVALUATION REPORT")
    print("="*50)
    
    for m in MARGINS:
        res = results_by_margin[m]
        tot = res["total"]
        acc_c = res["accepted_correct"]
        acc_w = res["accepted_wrong"]
        unc = res["uncertain"]
        no_d = res["no_detect"]
        
        accepted_total = acc_c + acc_w
        acc_rate = (acc_c / accepted_total * 100) if accepted_total > 0 else 0
        
        print(f"\n--- THRESHOLD MARGIN: {m:.2f} (Top-1 >= {CONF_THRESHOLD}) ---")
        print(f"Total Evaluated: {tot}")
        print(f"Accepted & Correct: {acc_c} ({acc_c/tot*100:.1f}%)")
        print(f"Accepted & WRONG (Confident Failures): {acc_w} ({acc_w/tot*100:.1f}%)")
        print(f"Uncertain: {unc} ({unc/tot*100:.1f}%)")
        print(f"Detection/Preproc Failures: {no_d} ({no_d/tot*100:.1f}%)")
        print(f"Accuracy of Accepted Predictions: {acc_rate:.2f}%")
        
        # Top Confusions
        sorted_conf = sorted(res["confusions"].items(), key=lambda x: x[1], reverse=True)
        if sorted_conf:
            print("\nTop Confusion Pairs (Expected -> Predicted):")
            for pair, count in sorted_conf[:10]:
                print(f"  {pair}: {count} times")
                
    # Save a text report to artifacts (using DEFAULT_MARGIN)
    report_path = os.path.join(os.path.dirname(MANIFEST_PATH), "static_error_report.txt")
    with open(report_path, "w") as f:
        f.write(f"STATIC PIPELINE EVALUATION REPORT (Default Margin: {DEFAULT_MARGIN})\n\n")
        res = results_by_margin[DEFAULT_MARGIN]
        tot = res["total"]
        f.write(f"Total: {tot}\n")
        f.write(f"Correct: {res['accepted_correct']}\n")
        f.write(f"Wrong: {res['accepted_wrong']}\n")
        f.write(f"Uncertain: {res['uncertain']}\n")
        
        f.write("\nTop Confusion Pairs:\n")
        for pair, count in sorted(res["confusions"].items(), key=lambda x: x[1], reverse=True)[:15]:
            f.write(f"{pair}: {count}\n")
            
        f.write("\nPer-Class Accuracy (Accepted Correct / Total):\n")
        for cls in sorted(res["class_total"].keys()):
            c_correct = res["class_correct"][cls]
            c_total = res["class_total"][cls]
            f.write(f"{cls}: {c_correct}/{c_total} ({c_correct/c_total*100:.1f}%)\n")
            
    print(f"\nFull report saved to {report_path}")
    print(f"Failure bank logged to {FAILURE_BANK_DIR}")

if __name__ == "__main__":
    main()
