import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.evaluate_classifier import evaluate_classifier
from stgcn_models.static_mlp import StaticMLP


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY_PATH = os.path.join(ROOT, "MODEL_GENERALIZATION_SUMMARY.md")
REPORT_PATH = os.path.join(ROOT, "outputs", "reports", "release_verification.json")
STATIC_CKPT_DIR = os.path.join(ROOT, "outputs", "checkpoints", "static_mlp_robusthands_v2")


def _read_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _top_k_accuracy(probabilities, targets, k):
    top_k = np.argsort(probabilities, axis=1)[:, -min(k, probabilities.shape[1]):]
    return float(np.mean([target in row for target, row in zip(targets, top_k)])) if len(targets) else 0.0


def _evaluate_static_split(model, split, device):
    data = np.load(os.path.join(ROOT, "data", "robust_processed", f"robust_static_{split}_data.npy"))
    targets = np.load(os.path.join(ROOT, "data", "robust_processed", f"robust_static_{split}_labels.npy"))
    probabilities = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(data), 512):
            batch = torch.tensor(data[start:start + 512], dtype=torch.float32, device=device)
            probabilities.append(torch.softmax(model(batch), dim=1).cpu().numpy())
    probabilities = np.vstack(probabilities)
    predictions = np.argmax(probabilities, axis=1)
    result = {
        "samples": int(len(targets)),
        "top1_accuracy": _top_k_accuracy(probabilities, targets, 1),
        "top2_accuracy": _top_k_accuracy(probabilities, targets, 2),
        "top3_accuracy": _top_k_accuracy(probabilities, targets, 3),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
    }
    if split == "test":
        sorted_probs = np.sort(probabilities, axis=1)
        accepted = (sorted_probs[:, -1] >= 0.70) & ((sorted_probs[:, -1] - sorted_probs[:, -2]) >= 0.15)
        result["abstention_gate"] = {
            "confidence_threshold": 0.70,
            "margin_threshold": 0.15,
            "coverage": float(accepted.mean()),
            "accuracy_when_answered": float((predictions[accepted] == targets[accepted]).mean()) if accepted.any() else 0.0,
        }
    return result


def _static_split_audit():
    split_records = {}
    for split in ("train", "validation", "test"):
        payload = _read_json(
            os.path.join(ROOT, "data", "robust_splits", f"robust_static_{split}_split.json"),
            {"records": []},
        )
        split_records[split] = payload.get("records", [])

    def overlap_count(key):
        locations = defaultdict(set)
        for split, records in split_records.items():
            for record in records:
                value = record.get(key)
                if value:
                    locations[value].add(split)
        return sum(len(splits) > 1 for splits in locations.values())

    split_paths = {
        split: {os.path.normcase(os.path.abspath(record.get("source_path", ""))) for record in records}
        for split, records in split_records.items()
    }
    manifest_counts = {"train": 0, "validation": 0, "test": 0, "external": 0}
    manifest_path = os.path.join(ROOT, "data", "static_real_validation_manifest.csv")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                path = os.path.normcase(os.path.abspath(row["image_path"]))
                matched = False
                for split in ("train", "validation", "test"):
                    if path in split_paths[split]:
                        manifest_counts[split] += 1
                        matched = True
                        break
                if not matched:
                    manifest_counts["external"] += 1

    return {
        "signer_independent": False,
        "source_group_overlap_count": overlap_count("source_group"),
        "near_duplicate_overlap_count": overlap_count("near_duplicate_group"),
        "exact_path_overlap_count": overlap_count("source_path"),
        "real_validation_manifest_reconciliation": manifest_counts,
    }


def evaluate_static():
    class_map = _read_json(os.path.join(STATIC_CKPT_DIR, "static_class_map.json"), {})
    checkpoint_path = os.path.join(STATIC_CKPT_DIR, "static_mlp_best.pth")
    if not class_map or not os.path.exists(checkpoint_path):
        raise FileNotFoundError("Robust static checkpoint or class map is missing")
    test_data = np.load(os.path.join(ROOT, "data", "robust_processed", "robust_static_test_data.npy"), mmap_mode="r")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StaticMLP(input_dim=int(np.prod(test_data.shape[1:])), num_classes=len(class_map)).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    metrics = {split: _evaluate_static_split(model, split, device) for split in ("train", "validation", "test")}
    return {
        "checkpoint": checkpoint_path,
        "architecture": "MLP diagnostic baseline",
        "classes": len(class_map),
        "metrics": metrics,
        "top1_train_test_gap": metrics["train"]["top1_accuracy"] - metrics["test"]["top1_accuracy"],
        "split_audit": _static_split_audit(),
        "status": "controlled_pilot_only",
        "reason": "High internal accuracy is not external signer-independent evidence, and MLP-only production is prohibited by the project specification.",
    }


def main():
    static = evaluate_static()
    motion = evaluate_classifier()
    motion_native = _read_json(
        os.path.join(ROOT, "outputs", "checkpoints", "motion_stgcn_grouped_v2", "evaluation_summary.json"),
        {},
    )
    motion_evaluation = motion_native.get("evaluation", {})
    if "train" in motion_evaluation and "test" in motion_evaluation:
        motion["top1_train_test_gap"] = (
            motion_evaluation["train"].get("accuracy", 0.0) - motion_evaluation["test"].get("accuracy", 0.0)
        )
    calibration = _read_json(os.path.join(ROOT, "outputs", "reports", "calibration.json"), {"status": "not_evaluated"})
    unknown_rejection = _read_json(os.path.join(ROOT, "outputs", "reports", "unknown_rejection.json"), {"status": "not_evaluated"})
    static_diagnostics = _read_json(
        os.path.join(ROOT, "outputs", "reports", "static_evaluation_metrics.json"),
        {"status": "not_evaluated"},
    )
    result = {
        "metric_definition": "T1/T2/T3 are interpreted as Top-1/Top-2/Top-3; best-one is Top-1.",
        "static": static,
        "other_static_internal_diagnostics": static_diagnostics,
        "motion": motion,
        "motion_calibration": calibration,
        "unknown_rejection": unknown_rejection,
        "real_world_recommendation": {
            "approved_model": None,
            "static": "Controlled pilot only with abstention and human confirmation.",
            "motion": "Research/demo only; not approved for real-world deployment.",
        },
    }
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    static_test = static["metrics"]["test"]
    lines = [
        "# Model Generalization and Real-World Readiness",
        "",
        "## Decision",
        "",
        "No model is approved for unrestricted real-world deployment. High internal accuracy is not treated as proof of reliability.",
        "",
        "## Metric meaning",
        "",
        "T1, T2, and T3 are interpreted as Top-1, Top-2, and Top-3 accuracy. Best-one accuracy is Top-1.",
        "",
        "## Static robust-v2 diagnostic baseline",
        "",
        f"- Top-1: {static_test['top1_accuracy']:.4f}",
        f"- Top-2: {static_test['top2_accuracy']:.4f}",
        f"- Top-3: {static_test['top3_accuracy']:.4f}",
        f"- Macro F1: {static_test['macro_f1']:.4f}",
        f"- Train-to-test Top-1 gap: {static['top1_train_test_gap']:.4f}",
        f"- Source groups shared across splits: {static['split_audit']['source_group_overlap_count']}",
        f"- External images in the 880-image 'real validation' manifest: {static['split_audit']['real_validation_manifest_reconciliation']['external']}",
        "- Verdict: controlled pilot only, with abstention and human confirmation.",
        "",
        "## Other static checkpoints (internal diagnostics only)",
        "",
    ]
    for model_name, metrics in static_diagnostics.get("models", {}).items():
        lines.append(
            f"- {model_name}: Top-1 {metrics['top1']:.4f}, Top-2 {metrics['top2']:.4f}, "
            f"Top-3 {metrics['top3']:.4f}, Macro F1 {metrics['macro_f1']:.4f}"
        )
    lines.extend([
        "- These checkpoints use the same non-external test lineage and are not release candidates.",
        "",
        "## Motion grouped-v2 ST-GCN",
        "",
        f"- Unique test tensors: {motion['samples']}",
        f"- Top-1: {motion['top1_accuracy']:.4f}",
        f"- Top-2: {motion['top2_accuracy']:.4f}",
        f"- Top-3: {motion['top3_accuracy']:.4f}",
        f"- Macro F1: {motion['macro_f1']:.4f}",
        f"- Train-to-test Top-1 gap: {motion.get('top1_train_test_gap', 'not evaluated')}",
        "- Signer-independent: no; signer IDs are unverified filename heuristics and occur across splits.",
        f"- Calibration ECE after temperature scaling: {calibration.get('test_calibrated', {}).get('ece', 'not evaluated')}",
        f"- Unknown rejection: {unknown_rejection.get('status', 'not_evaluated')}",
        "- Verdict: research/demo only.",
        "",
        "## Required before promotion",
        "",
        "- Authoritative signer identities and genuinely held-out signers.",
        "- Enough independent signers per class, or a reduced validated vocabulary.",
        "- A genuinely external static and motion test set.",
        "- Genuine out-of-vocabulary rejection data and a passing precision gate.",
        "- BIM expert review and human-factors testing.",
    ])
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
