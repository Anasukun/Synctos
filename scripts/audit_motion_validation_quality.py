import argparse
import csv
import json
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_motion_stgcn_grouped_v2 import (
    MotionDataset,
    build_model,
    encode_labels,
    evaluate,
    load_motion_split,
    normalize_label_text,
    resample_temporal_axis,
    write_eval_artifacts,
    write_label_quality_audit,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default="outputs/checkpoints/motion_stgcn_grouped_v2")
    args = parser.parse_args()

    config_path = os.path.join(args.ckpt_dir, "training_config.json")
    class_map_path = os.path.join(args.ckpt_dir, "class_map.json")
    checkpoint_path = os.path.join(args.ckpt_dir, "motion_stgcn_grouped_v2_best.pth")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(class_map_path, "r", encoding="utf-8") as f:
        class_map = json.load(f)

    idx_to_label = {int(idx): label for idx, label in class_map.items()}
    label_to_idx = {label: idx for idx, label in idx_to_label.items()}

    X_val, val_labels, val_meta = load_motion_split("validation")
    y_val, valid_idx = encode_labels(val_labels, label_to_idx)
    X_val = resample_temporal_axis(X_val[valid_idx], int(config.get("temporal_length", 32)))
    val_meta = [val_meta[i] for i in valid_idx] if val_meta else []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_size = "tiny" if config.get("model") == "TinyMotionSTGCN" else "compact"
    model = build_model(
        model_size,
        len(idx_to_label),
        float(config.get("dropout", 0.30)),
        in_channels=int(config.get("input_channels", 3)),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    dataset = MotionDataset(X_val, y_val, augment=False, feature_mode=config.get("motion_features", "coords"))
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(config.get("batch_size", 256)), shuffle=False)
    criterion = torch.nn.CrossEntropyLoss()
    result = evaluate(model, loader, criterion, device)

    confusions = write_eval_artifacts(args.ckpt_dir, "validation", result, idx_to_label)
    write_label_quality_audit(args.ckpt_dir, "validation", result, val_meta, idx_to_label)

    suspect_path = os.path.join(args.ckpt_dir, "validation_label_quality_suspects.csv")
    suspect_rows = []
    for idx, (target, pred) in enumerate(zip(result["targets"], result["preds"])):
        if int(target) == int(pred) or idx >= len(val_meta):
            continue
        meta = val_meta[idx]
        filepath = meta.get("filepath", "")
        filename = normalize_label_text(os.path.splitext(os.path.basename(filepath))[0])
        true_label = idx_to_label[int(target)]
        pred_label = idx_to_label[int(pred)]
        filename_has_true = normalize_label_text(true_label) in filename
        filename_has_pred = normalize_label_text(pred_label) in filename
        if (not filename_has_true) or filename_has_pred:
            suspect_rows.append({
                "index": idx,
                "true": true_label,
                "predicted": pred_label,
                "filepath": filepath,
                "filename_contains_true": filename_has_true,
                "filename_contains_predicted": filename_has_pred,
            })

    with open(suspect_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["index", "true", "predicted", "filepath", "filename_contains_true", "filename_contains_predicted"],
        )
        writer.writeheader()
        writer.writerows(suspect_rows)

    summary = {
        "split": "validation",
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "main_validation_confusions": [
            {"count": count, "true": true_label, "predicted": pred_label}
            for count, true_label, pred_label in confusions
        ],
        "label_quality_suspect_count": len(suspect_rows),
        "artifacts": {
            "validation_confusions": os.path.join(args.ckpt_dir, "validation_confusions.csv"),
            "validation_label_quality": os.path.join(args.ckpt_dir, "validation_misclassified_label_quality.csv"),
            "validation_label_quality_suspects": suspect_path,
        },
    }
    with open(os.path.join(args.ckpt_dir, "validation_quality_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
