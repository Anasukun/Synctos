import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.extract_landmarks import process_video
from scripts.predict_video import DEFAULT_CKPT_DIR, load_motion_model
from scripts.train_motion_stgcn_grouped_v2 import format_raw_video_tensor, valid_hand_frame_count


DEFAULT_KNOWN_PROBS = "outputs/technical_artifacts/motion_known_probabilities.npy"
DEFAULT_UNKNOWN_PROBS = "data/evaluation/unknown_motion_probabilities.npy"
REPORT_PATH = "outputs/reports/unknown_rejection.json"


def collect_unknown_probabilities(video_dir, ckpt_dir, output_path, min_valid_frames=8):
    extensions = ("*.mp4", "*.mov", "*.avi", "*.mkv")
    videos = sorted(
        {
            path
            for pattern in extensions
            for path in glob.glob(os.path.join(video_dir, "**", pattern), recursive=True)
        }
    )
    if not videos:
        raise FileNotFoundError(f"No unknown/OOV videos found under {video_dir}")

    model, _, temporal_length, feature_mode, device = load_motion_model(ckpt_dir)
    probabilities = []
    rejected_files = []
    for path in videos:
        sequence = process_video(path)
        valid_frames = valid_hand_frame_count(sequence)
        if valid_frames < min_valid_frames:
            rejected_files.append({"filepath": path, "reason": "too_few_valid_hand_frames", "valid_frames": valid_frames})
            continue
        tensor = format_raw_video_tensor(sequence, temporal_length, feature_mode).to(device)
        with torch.no_grad():
            probabilities.append(torch.softmax(model(tensor), dim=1)[0].cpu().numpy())

    if not probabilities:
        raise RuntimeError("No OOV video produced enough valid hand frames for evaluation")
    array = np.asarray(probabilities, dtype=np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.save(output_path, array)
    return {
        "video_directory": video_dir,
        "videos_found": len(videos),
        "videos_evaluated": len(array),
        "videos_rejected_by_landmark_quality": len(rejected_files),
        "rejected_files": rejected_files,
    }


def rejection_mask(probabilities, confidence_threshold=0.70, margin_threshold=0.10):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2 or not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities must be a finite N x C array with at least two classes")
    top2 = np.partition(probabilities, -2, axis=1)[:, -2:]
    confidence = top2[:, 1]
    margin = top2[:, 1] - top2[:, 0]
    return (confidence < confidence_threshold) | (margin < margin_threshold)


def compute_rejection_metrics(known_probabilities, unknown_probabilities, confidence_threshold=0.70, margin_threshold=0.10):
    known_rejected = rejection_mask(known_probabilities, confidence_threshold, margin_threshold)
    unknown_rejected = rejection_mask(unknown_probabilities, confidence_threshold, margin_threshold)
    true_positive = int(unknown_rejected.sum())
    false_positive = int(known_rejected.sum())
    rejected_total = true_positive + false_positive
    return {
        "known_samples": int(len(known_rejected)),
        "unknown_samples": int(len(unknown_rejected)),
        "known_false_rejections": false_positive,
        "unknown_correct_rejections": true_positive,
        "rejection_precision": true_positive / rejected_total if rejected_total else 0.0,
        "unknown_recall": true_positive / len(unknown_rejected) if len(unknown_rejected) else 0.0,
        "known_acceptance_rate": float((~known_rejected).mean()) if len(known_rejected) else 0.0,
    }


def evaluate_unknown_rejection(known_path, unknown_path, confidence_threshold=0.70, margin_threshold=0.10):
    missing = [path for path in (known_path, unknown_path) if not os.path.exists(path)]
    if missing:
        return {
            "status": "not_evaluated",
            "reason": "Unknown-rejection precision requires both known and genuine out-of-vocabulary probabilities.",
            "missing_files": missing,
            "required_unknown_file": unknown_path,
        }

    known_probabilities = np.load(known_path)
    unknown_probabilities = np.load(unknown_path)
    metrics = compute_rejection_metrics(
        known_probabilities,
        unknown_probabilities,
        confidence_threshold,
        margin_threshold,
    )
    return {
        "status": "evaluated",
        "known_probabilities": known_path,
        "unknown_probabilities": unknown_path,
        "confidence_threshold": confidence_threshold,
        "margin_threshold": margin_threshold,
        **metrics,
        "precision_gate": 0.95,
        "gate_passed": metrics["rejection_precision"] >= 0.95,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--known-probs", default=DEFAULT_KNOWN_PROBS)
    parser.add_argument("--unknown-probs", default=DEFAULT_UNKNOWN_PROBS)
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--unknown-video-dir")
    parser.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    parser.add_argument("--min-valid-frames", type=int, default=8)
    args = parser.parse_args()
    collection = None
    if args.unknown_video_dir:
        try:
            collection = collect_unknown_probabilities(
                args.unknown_video_dir,
                args.ckpt_dir,
                args.unknown_probs,
                min_valid_frames=args.min_valid_frames,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            report = {"status": "not_evaluated", "reason": str(exc)}
            os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
            with open(REPORT_PATH, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(json.dumps(report, indent=2))
            raise SystemExit(2) from None
    report = evaluate_unknown_rejection(args.known_probs, args.unknown_probs, args.threshold, args.margin)
    report["checkpoint_dir"] = args.ckpt_dir
    if collection is not None:
        report["unknown_video_collection"] = collection
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "evaluated" else 2)


if __name__ == "__main__":
    main()
