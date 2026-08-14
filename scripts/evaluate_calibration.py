import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_motion_stgcn_grouped_v2 import (
    MotionDataset,
    build_model,
    encode_labels,
    load_motion_split,
    resample_temporal_axis,
)


DEFAULT_CKPT_DIR = "outputs/checkpoints/motion_stgcn_grouped_v2"
REPORT_PATH = "outputs/reports/calibration.json"
KNOWN_PROBS_PATH = "outputs/technical_artifacts/motion_known_probabilities.npy"


def compute_ece(probabilities, targets, n_bins=15):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if probabilities.ndim != 2 or probabilities.shape[0] != targets.shape[0]:
        raise ValueError("probabilities must be N x C and align with targets")
    if probabilities.shape[0] == 0:
        return 0.0

    predictions = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1)
    correct = predictions == targets
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        in_bin = (confidences >= lower if index == 0 else confidences > lower) & (confidences <= upper)
        if not np.any(in_bin):
            continue
        ece += abs(float(correct[in_bin].mean()) - float(confidences[in_bin].mean())) * float(in_bin.mean())
    return ece


def _load_runtime(ckpt_dir, split):
    with open(os.path.join(ckpt_dir, "training_config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(os.path.join(ckpt_dir, "class_map.json"), "r", encoding="utf-8") as f:
        class_map = json.load(f)

    idx_to_label = {int(idx): label for idx, label in class_map.items()}
    label_to_idx = {label: idx for idx, label in idx_to_label.items()}
    X, labels, _ = load_motion_split(split)
    y, valid_indices = encode_labels(labels, label_to_idx)
    X = resample_temporal_axis(X[valid_indices], int(config.get("temporal_length", 32)))
    feature_mode = config.get("motion_features", "coords")
    dataset = MotionDataset(X, y, augment=False, feature_mode=feature_mode)
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(config.get("batch_size", 256)), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_size = "tiny" if config.get("model") == "TinyMotionSTGCN" else "compact"
    model = build_model(
        model_size,
        len(idx_to_label),
        float(config.get("dropout", 0.30)),
        in_channels=int(config.get("input_channels", 3)),
    ).to(device)
    checkpoint_path = os.path.join(ckpt_dir, "motion_stgcn_grouped_v2_best.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, loader, device


def _collect_logits(model, loader, device):
    logits = []
    targets = []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            logits.append(model(X_batch.to(device)).cpu())
            targets.append(y_batch.cpu())
    return torch.cat(logits), torch.cat(targets)


def _fit_temperature(logits, targets):
    candidates = torch.logspace(-1.0, 1.0, steps=161)
    losses = torch.stack([torch.nn.functional.cross_entropy(logits / value, targets) for value in candidates])
    return float(candidates[int(torch.argmin(losses))])


def _split_metrics(logits, targets, temperature=1.0):
    scaled = logits / temperature
    probabilities = torch.softmax(scaled, dim=1).numpy()
    return {
        "samples": int(len(targets)),
        "nll": float(torch.nn.functional.cross_entropy(scaled, targets)),
        "ece": compute_ece(probabilities, targets.numpy()),
        "probabilities": probabilities,
    }


def evaluate_calibration(ckpt_dir=DEFAULT_CKPT_DIR, n_bins=15):
    validation_model, validation_loader, device = _load_runtime(ckpt_dir, "validation")
    validation_logits, validation_targets = _collect_logits(validation_model, validation_loader, device)
    temperature = _fit_temperature(validation_logits, validation_targets)

    test_model, test_loader, device = _load_runtime(ckpt_dir, "test")
    test_logits, test_targets = _collect_logits(test_model, test_loader, device)
    uncalibrated = _split_metrics(test_logits, test_targets)
    calibrated = _split_metrics(test_logits, test_targets, temperature=temperature)

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(KNOWN_PROBS_PATH), exist_ok=True)
    np.save(KNOWN_PROBS_PATH, calibrated.pop("probabilities"))
    uncalibrated.pop("probabilities")
    report = {
        "checkpoint_dir": ckpt_dir,
        "temperature_selected_on_validation": temperature,
        "test_uncalibrated": uncalibrated,
        "test_calibrated": calibrated,
        "ece_gate": 0.05,
        "gate_passed": calibrated["ece"] <= 0.05,
        "known_probabilities": KNOWN_PROBS_PATH,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    parser.add_argument("--bins", type=int, default=15)
    args = parser.parse_args()
    report = evaluate_calibration(args.ckpt_dir, args.bins)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
