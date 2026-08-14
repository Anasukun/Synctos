import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.predict import apply_logit_mask, load_static_model
from scripts.robust_hand_detector import RobustHandDetector
from scripts.static_preprocessing import preprocess_static_sample


def predict_from_frames(folder_path, threshold=0.70, margin=0.15, static_type="all"):
    patterns = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    frame_paths = sorted({path for pattern in patterns for path in glob.glob(os.path.join(folder_path, pattern))})
    if not frame_paths:
        return {"status": "ERROR", "error": f"No image frames found in {folder_path}"}

    model, idx_to_label, label_groups, device = load_static_model()
    probabilities = []
    detector = RobustHandDetector(max_attempts=1)
    try:
        for frame_path in frame_paths:
            image = ImageOps.exif_transpose(Image.open(frame_path)).convert("RGB")
            landmarks, _, _, _, _ = detector.detect(image)
            if landmarks is None:
                continue
            processed, _ = preprocess_static_sample(landmarks, target_frames=1)
            if processed is None:
                continue
            tensor = torch.tensor(processed.reshape(1, -1), dtype=torch.float32, device=device)
            with torch.no_grad():
                probabilities.append(apply_logit_mask(model(tensor), static_type, label_groups, idx_to_label).cpu().numpy())
    finally:
        detector.close()

    if not probabilities:
        return {
            "status": "NO RELIABLE HAND DETECTION",
            "total_frames": len(frame_paths),
            "detected_frames": 0,
        }

    averaged = np.mean(probabilities, axis=0)
    top_indices = np.argsort(averaged)[::-1][:3]
    top3 = [{"sign": idx_to_label[int(idx)], "confidence": float(averaged[idx])} for idx in top_indices]
    top_margin = top3[0]["confidence"] - (top3[1]["confidence"] if len(top3) > 1 else 0.0)
    uncertain = top3[0]["confidence"] < threshold or top_margin < margin
    return {
        "status": "UNKNOWN / UNSURE" if uncertain else "CONFIDENT",
        "prediction": "UNKNOWN / UNSURE" if uncertain else top3[0]["sign"],
        "confidence": top3[0]["confidence"],
        "top1_top2_margin": top_margin,
        "total_frames": len(frame_paths),
        "detected_frames": len(probabilities),
        "top3": top3,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, help="Folder containing ordered near-static image frames")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--static-type", choices=["all", "alphabet", "number", "word_action"], default="all")
    args = parser.parse_args()
    result = predict_from_frames(args.frames, args.threshold, args.margin, args.static_type)
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result.get("status") == "ERROR" else 0)


if __name__ == "__main__":
    main()
