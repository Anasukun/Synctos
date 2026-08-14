import argparse
import json
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_motion_stgcn_grouped_v2 import build_model, predict_raw_video


DEFAULT_CKPT_DIR = "outputs/checkpoints/motion_stgcn_grouped_v2"


def load_motion_model(ckpt_dir=DEFAULT_CKPT_DIR):
    config_path = os.path.join(ckpt_dir, "training_config.json")
    class_map_path = os.path.join(ckpt_dir, "class_map.json")
    for path in (config_path, class_map_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required motion artifact not found: {path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    checkpoint_name = config.get("checkpoint_file", "motion_stgcn_grouped_v2_best.pth")
    checkpoint_path = os.path.join(ckpt_dir, checkpoint_name)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Required motion artifact not found: {checkpoint_path}")
    with open(class_map_path, "r", encoding="utf-8") as f:
        class_map = json.load(f)

    idx_to_label = {int(idx): label for idx, label in class_map.items()}
    model_size = "tiny" if config.get("model") == "TinyMotionSTGCN" else "compact"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        model_size,
        len(idx_to_label),
        float(config.get("dropout", 0.30)),
        in_channels=int(config.get("input_channels", 3)),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, idx_to_label, int(config.get("temporal_length", 32)), config.get("motion_features", "coords"), device


def predict_video(video_path, threshold=0.70, margin=0.10, min_valid_frames=8, ckpt_dir=DEFAULT_CKPT_DIR):
    if not os.path.exists(video_path):
        return {"status": "ERROR", "error": f"Video not found: {video_path}"}
    try:
        model, idx_to_label, temporal_length, feature_mode, device = load_motion_model(ckpt_dir)
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        return {"status": "ERROR", "error": str(exc)}
    return predict_raw_video(
        video_path,
        model,
        idx_to_label,
        temporal_length,
        device,
        threshold=threshold,
        margin=margin,
        min_valid_frames=min_valid_frames,
        feature_mode=feature_mode,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Raw dynamic-sign video")
    parser.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--min-valid-frames", type=int, default=8)
    args = parser.parse_args()
    result = predict_video(
        args.input,
        threshold=args.threshold,
        margin=args.margin,
        min_valid_frames=args.min_valid_frames,
        ckpt_dir=args.ckpt_dir,
    )
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result.get("status") != "ERROR" else 1)


if __name__ == "__main__":
    main()
