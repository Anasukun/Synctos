import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.predict_video import DEFAULT_CKPT_DIR, load_motion_model
from scripts.train_motion_stgcn_grouped_v2 import MotionDataset, encode_labels, load_motion_split, resample_temporal_axis


REPORT_FILE = "outputs/reports/evaluation.md"
METRICS_FILE = "outputs/reports/evaluation_metrics.json"
CM_FILE = "outputs/reports/confusion_matrix.png"
SPLIT_AUDIT_FILE = "outputs/technical_artifacts/motion_split_audit.json"
CALIBRATION_FILE = "outputs/reports/calibration.json"
UNKNOWN_REJECTION_FILE = "outputs/reports/unknown_rejection.json"
EXPERT_REVIEW_FILE = "outputs/reports/expert_review.json"


def _read_json(path, default=None):
    if not os.path.exists(path):
        return {} if default is None else default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _same_checkpoint_dir(left, right):
    return os.path.normcase(os.path.abspath(left or "")) == os.path.normcase(os.path.abspath(right or ""))


def top_k_accuracy(probabilities, targets, k):
    probabilities = np.asarray(probabilities)
    targets = np.asarray(targets)
    if probabilities.ndim != 2 or len(probabilities) != len(targets):
        raise ValueError("probabilities and targets must align")
    if not len(targets):
        return 0.0
    top_k = np.argsort(probabilities, axis=1)[:, -min(k, probabilities.shape[1]):]
    return float(np.mean([target in row for target, row in zip(targets, top_k)]))


def evaluate_classifier(ckpt_dir=DEFAULT_CKPT_DIR):
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    model, idx_to_label, temporal_length, feature_mode, device = load_motion_model(ckpt_dir)
    label_to_idx = {label: idx for idx, label in idx_to_label.items()}
    X_test, labels, _ = load_motion_split("test")
    y_test, valid_indices = encode_labels(labels, label_to_idx)
    X_test = resample_temporal_axis(X_test[valid_indices], temporal_length)
    dataset = MotionDataset(X_test, y_test, augment=False, feature_mode=feature_mode)
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False)

    probabilities = []
    targets = []
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in loader:
            logits = model(X_batch.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            targets.extend(y_batch.numpy())

    probabilities = np.vstack(probabilities)
    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.argmax(probabilities, axis=1)
    top1 = top_k_accuracy(probabilities, targets, 1)
    top2 = top_k_accuracy(probabilities, targets, 2)
    top3 = top_k_accuracy(probabilities, targets, 3)
    macro_f1 = f1_score(targets, predictions, average="macro", zero_division=0)
    weighted_f1 = f1_score(targets, predictions, average="weighted", zero_division=0)

    split_audit = _read_json(SPLIT_AUDIT_FILE)
    training_summary = _read_json(os.path.join(ckpt_dir, "evaluation_summary.json"))
    calibration = _read_json(CALIBRATION_FILE)
    unknown_rejection = _read_json(UNKNOWN_REJECTION_FILE)
    expert_review = _read_json(EXPERT_REVIEW_FILE)
    signer_independent = bool(split_audit.get("signer_independent", False))
    train_test_gap = training_summary.get("train_test_top1_gap")
    calibration_matches = _same_checkpoint_dir(calibration.get("checkpoint_dir"), ckpt_dir)
    unknown_rejection_matches = _same_checkpoint_dir(unknown_rejection.get("checkpoint_dir"), ckpt_dir)
    gates = {
        "motion_top1_at_least_0_90": top1 >= 0.90,
        "motion_top3_at_least_0_96": top3 >= 0.96,
        "macro_f1_at_least_0_85": macro_f1 >= 0.85,
        "signer_independent": signer_independent,
        "train_test_top1_gap_at_most_0_08": (
            train_test_gap is not None and float(train_test_gap) <= 0.08
        ),
        "calibration_ece_at_most_0_05": calibration_matches and bool(calibration.get("gate_passed", False)),
        "unknown_rejection_precision_at_least_0_95": (
            unknown_rejection_matches and bool(unknown_rejection.get("gate_passed", False))
        ),
        "bim_expert_and_human_factors_review": bool(expert_review.get("gate_passed", False)),
    }
    metrics = {
        "checkpoint_dir": ckpt_dir,
        "split": "test",
        "samples": int(len(targets)),
        "classes": len(idx_to_label),
        "top1_accuracy": top1,
        "top2_accuracy": top2,
        "top3_accuracy": top3,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "train_test_top1_gap": train_test_gap,
        "release_gates": gates,
        "status": "production_candidate" if all(gates.values()) else "research_only",
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report = [
        "# Motion Model Evaluation Report",
        "",
        f"- Checkpoint directory: `{ckpt_dir}`",
        f"- Split method: {split_audit.get('mode', split_audit.get('group_key', 'unknown'))}",
        f"- Samples: {len(targets)}",
        f"- Classes: {len(idx_to_label)}",
        f"- Top-1 accuracy: {top1:.4f}",
        f"- Top-2 accuracy: {top2:.4f}",
        f"- Top-3 accuracy: {top3:.4f}",
        f"- Macro F1: {macro_f1:.4f}",
        f"- Weighted F1: {weighted_f1:.4f}",
        "",
        "## Release gates",
        "",
        f"- Motion Top-1 >= 90%: {'PASS' if gates['motion_top1_at_least_0_90'] else 'FAIL'}",
        f"- Motion Top-3 >= 96%: {'PASS' if gates['motion_top3_at_least_0_96'] else 'FAIL'}",
        f"- Macro F1 >= 85%: {'PASS' if gates['macro_f1_at_least_0_85'] else 'FAIL'}",
        f"- Signer-independent evaluation: {'PASS' if signer_independent else 'FAIL'}",
        f"- Train/test Top-1 gap <= 8 points: {'PASS' if gates['train_test_top1_gap_at_most_0_08'] else 'FAIL'}",
        f"- Calibration ECE <= 5% for this checkpoint: {'PASS' if gates['calibration_ece_at_most_0_05'] else 'FAIL'}",
        f"- Unknown rejection precision >= 95%: {'PASS' if gates['unknown_rejection_precision_at_least_0_95'] else 'FAIL'}",
        f"- BIM expert and human-factors review: {'PASS' if gates['bim_expert_and_human_factors_review'] else 'FAIL'}",
        f"- Final status: **{metrics['status']}**",
        "",
        "Accuracy alone is not a real-world readiness claim. Calibration, genuine out-of-vocabulary rejection, external signers, and BIM expert review must also pass.",
    ]
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")

    cm = confusion_matrix(targets, predictions, labels=list(range(len(idx_to_label))))
    plt.figure(figsize=(18, 16))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Grouped Motion Test Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted class index")
    plt.ylabel("True class index")
    plt.tight_layout()
    plt.savefig(CM_FILE, dpi=150)
    plt.close()
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    args = parser.parse_args()
    print(json.dumps(evaluate_classifier(args.ckpt_dir), indent=2))
