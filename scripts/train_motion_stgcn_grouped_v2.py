import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.extract_landmarks import process_video
from scripts.preprocess_skeleton import normalize_skeleton
from stgcn_models.stgcn import CompactMotionSTGCN, TinyMotionSTGCN


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPH_OUT = os.path.join(ROOT, "data", "processed", "graphs")
SPLIT_AUDIT_FILE = os.path.join(ROOT, "outputs", "technical_artifacts", "motion_split_audit.json")
OUT_DIR = os.path.join(ROOT, "outputs", "checkpoints", "motion_stgcn_realworld_v1")
BEST_CHECKPOINT_NAME = "motion_stgcn_realworld_v1_best.pth"


def validate_split_contract(research_only=False, audit_path=SPLIT_AUDIT_FILE):
    if not os.path.exists(audit_path):
        raise FileNotFoundError(
            "Motion split audit is missing. Run create_splits.py with an authoritative signer manifest."
        )
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)

    signer_independent = bool(audit.get("signer_independent", False))
    authoritative = audit.get("signer_id_source") == "authoritative_manifest"
    no_overlap = int(audit.get("signer_group_overlap_count", -1)) == 0
    if research_only:
        return audit
    if not signer_independent or not authoritative or not no_overlap:
        raise RuntimeError(
            "Refusing real-world training: splits are not authoritative signer-held-out splits. "
            "Create data/metadata/signer_manifest.csv and run create_splits.py, or pass "
            "--research-only for an explicitly non-deployable experiment."
        )
    return audit


def validate_metadata_signer_isolation(split_metadata, require_authoritative=True):
    signer_sets = {}
    for split, rows in split_metadata.items():
        if not rows:
            raise ValueError(f"{split} metadata is missing or empty")
        signer_sets[split] = {
            str(row.get("signer_group", "")).strip()
            for row in rows
            if str(row.get("signer_group", "")).strip() not in ("", "unknown")
        }
        if len(signer_sets[split]) == 0:
            raise ValueError(f"{split} contains no verified signer groups")
        if require_authoritative and any(
            row.get("signer_id_source") != "authoritative_manifest" for row in rows
        ):
            raise ValueError(f"{split} contains non-authoritative signer metadata")

    overlaps = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = sorted(signer_sets[left] & signer_sets[right])
        if shared:
            overlaps[f"{left}_{right}"] = shared
    if overlaps:
        raise ValueError(f"Signer leakage detected in tensor metadata: {overlaps}")
    return {split: len(signers) for split, signers in signer_sets.items()}


def validate_tensor_class_coverage(split_metadata):
    labels_by_split = {
        split: {str(row.get("label", "")).strip() for row in rows if row.get("label")}
        for split, rows in split_metadata.items()
    }
    expected = labels_by_split["train"]
    errors = []
    for split in ("validation", "test"):
        missing = sorted(expected - labels_by_split[split])
        extra = sorted(labels_by_split[split] - expected)
        if missing:
            errors.append(f"{split} is missing {len(missing)} training labels: {missing[:10]}")
        if extra:
            errors.append(f"{split} contains {len(extra)} labels absent from training: {extra[:10]}")
    if errors:
        raise ValueError("Post-preprocessing class coverage failed: " + "; ".join(errors))
    return {split: len(labels) for split, labels in labels_by_split.items()}
def load_motion_split(split):
    data_path = os.path.join(GRAPH_OUT, f"{split}_motion_data.npy")
    labels_path = os.path.join(GRAPH_OUT, f"{split}_motion_labels.json")
    metadata_path = os.path.join(GRAPH_OUT, f"{split}_motion_metadata.json")
    if not os.path.exists(data_path) or not os.path.exists(labels_path):
        raise FileNotFoundError(f"Missing motion tensor split: {split}")
    X = np.load(data_path)
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    metadata = []
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return X, labels, metadata


def build_label_map(train_labels):
    labels = sorted(set(train_labels))
    return {label: idx for idx, label in enumerate(labels)}


def encode_labels(labels, label_to_idx):
    valid_indices = [i for i, label in enumerate(labels) if label in label_to_idx]
    y = np.asarray([label_to_idx[labels[i]] for i in valid_indices], dtype=np.int64)
    return y, valid_indices


def resample_temporal_axis(X, target_frames):
    if target_frames is None or target_frames <= 0 or X.shape[2] == target_frames:
        return X
    if X.shape[2] > target_frames:
        indices = np.linspace(0, X.shape[2] - 1, target_frames, dtype=np.int64)
        return X[:, :, indices, :, :]
    pad = np.zeros((X.shape[0], X.shape[1], target_frames - X.shape[2], X.shape[3], X.shape[4]), dtype=X.dtype)
    return np.concatenate([X, pad], axis=2)


def add_motion_features_tensor(x, feature_mode):
    if feature_mode == "coords":
        return x

    coords = x[:3]
    valid = torch.linalg.vector_norm(coords, dim=0, keepdim=True) > 1e-6
    velocity = torch.zeros_like(coords)
    valid_pair = valid[:, 1:, :, :] & valid[:, :-1, :, :]
    velocity[:, 1:, :, :] = torch.where(
        valid_pair,
        coords[:, 1:, :, :] - coords[:, :-1, :, :],
        velocity[:, 1:, :, :],
    )
    speed = torch.linalg.vector_norm(velocity, dim=0, keepdim=True)
    speed = torch.where(valid, speed, torch.zeros_like(speed))
    return torch.cat([coords, velocity, speed], dim=0)


class MotionDataset(Dataset):
    def __init__(self, X, y, augment=False, feature_mode="coords"):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment
        self.feature_mode = feature_mode

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.y[idx]
        if self.augment:
            x = augment_motion_tensor(x)
        x = add_motion_features_tensor(x, self.feature_mode)
        return x, y


def augment_motion_tensor(x):
    coords = x[:3]
    valid_mask = torch.linalg.vector_norm(coords, dim=0, keepdim=True) > 1e-6
    if not torch.any(valid_mask):
        return x

    # Camera/viewpoint invariance without mirroring left/right semantics.
    angle = (torch.rand(1, dtype=x.dtype) - 0.5) * 0.60
    cos_angle = torch.cos(angle)
    sin_angle = torch.sin(angle)
    rotated = coords.clone()
    rotated[0] = coords[0] * cos_angle - coords[1] * sin_angle
    rotated[1] = coords[0] * sin_angle + coords[1] * cos_angle
    scale = 0.85 + torch.rand(1, dtype=x.dtype) * 0.30
    translation = (torch.rand(3, 1, 1, 1, dtype=x.dtype) - 0.5) * 0.16
    noise = torch.randn_like(rotated) * 0.010
    transformed = rotated * scale + translation + noise
    x[:3] = torch.where(valid_mask, transformed, torch.zeros_like(transformed))

    # Smooth speed/camera-timing variation. Nearest-neighbour validity masks
    # keep interpolation from inventing landmarks in padded regions.
    if x.shape[1] > 2 and torch.rand(1).item() < 0.80:
        frames = x.shape[1]
        base = torch.linspace(0, frames - 1, frames, dtype=x.dtype)
        center = (frames - 1) / 2.0
        speed = 0.80 + torch.rand(1, dtype=x.dtype) * 0.40
        offset = (torch.rand(1, dtype=x.dtype) - 0.5) * 4.0
        source = torch.clamp((base - center) * speed + center + offset, 0, frames - 1)
        left = torch.floor(source).long()
        right = torch.clamp(left + 1, max=frames - 1)
        weight = (source - left.to(source.dtype)).view(1, frames, 1, 1)
        warped = x[:, left, :, :] * (1.0 - weight) + x[:, right, :, :] * weight
        nearest = torch.round(source).long()
        warped_valid = valid_mask[:, nearest, :, :]
        x = torch.where(warped_valid, warped, torch.zeros_like(warped))
        valid_mask = warped_valid

    # Partial landmark and frame loss simulates real detector failures.
    if torch.rand(1).item() < 0.45:
        node_dropout = torch.rand(1, 1, x.shape[2], 1) < 0.05
        x = torch.where(node_dropout, torch.zeros_like(x), x)
    if torch.rand(1).item() < 0.35:
        max_drop = max(1, x.shape[1] // 12)
        drop_count = int(torch.randint(1, max_drop + 1, (1,)).item())
        drop_frames = torch.randperm(x.shape[1])[:drop_count]
        x[:, drop_frames, :, :] = 0.0

    shift_t = torch.randint(-4, 5, (1,)).item()
    if shift_t != 0:
        shifted = torch.zeros_like(x)
        if shift_t > 0:
            shifted[:, shift_t:, :, :] = x[:, :-shift_t, :, :]
        else:
            shifted[:, :shift_t, :, :] = x[:, -shift_t:, :, :]
        x = shifted

    return x


def make_balanced_sampler(y, cap=6.0):
    counts = np.bincount(y)
    sample_weights = 1.0 / np.maximum(counts[y], 1)
    sample_weights = sample_weights / np.mean(sample_weights)
    sample_weights = np.clip(sample_weights, 1.0 / cap, cap)
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def make_loaders(
    batch_size,
    temporal_length,
    feature_mode="coords",
    balanced_sampler=False,
    research_only=False,
):
    split_audit = validate_split_contract(research_only=research_only)
    X_train, train_labels, train_meta = load_motion_split("train")
    X_val, val_labels, val_meta = load_motion_split("validation")
    X_test, test_labels, test_meta = load_motion_split("test")

    label_to_idx = build_label_map(train_labels)
    y_train, train_idx = encode_labels(train_labels, label_to_idx)
    y_val, val_idx = encode_labels(val_labels, label_to_idx)
    y_test, test_idx = encode_labels(test_labels, label_to_idx)
    X_train = X_train[train_idx]
    X_val = X_val[val_idx]
    X_test = X_test[test_idx]
    X_train = resample_temporal_axis(X_train, temporal_length)
    X_val = resample_temporal_axis(X_val, temporal_length)
    X_test = resample_temporal_axis(X_test, temporal_length)
    train_meta = [train_meta[i] for i in train_idx] if train_meta else []
    val_meta = [val_meta[i] for i in val_idx] if val_meta else []
    test_meta = [test_meta[i] for i in test_idx] if test_meta else []
    signer_counts = None
    class_counts_by_split = None
    if not research_only:
        metadata_by_split = {"train": train_meta, "validation": val_meta, "test": test_meta}
        signer_counts = validate_metadata_signer_isolation(
            metadata_by_split
        )
        class_counts_by_split = validate_tensor_class_coverage(metadata_by_split)

    train_ds = MotionDataset(X_train, y_train, augment=True, feature_mode=feature_mode)
    train_eval_ds = MotionDataset(X_train, y_train, augment=False, feature_mode=feature_mode)
    val_ds = MotionDataset(X_val, y_val, augment=False, feature_mode=feature_mode)
    test_ds = MotionDataset(X_test, y_test, augment=False, feature_mode=feature_mode)
    sampler = make_balanced_sampler(y_train) if balanced_sampler else None

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=(sampler is None), sampler=sampler),
        "train_eval": DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False),
        "validation": DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    }
    data = {
        "label_to_idx": label_to_idx,
        "idx_to_label": {idx: label for label, idx in label_to_idx.items()},
        "y_train": y_train,
        "train_labels": train_labels,
        "val_labels": val_labels,
        "test_labels": test_labels,
        "train_meta": train_meta,
        "val_meta": val_meta,
        "test_meta": test_meta,
        "split_sizes": {
            "train": len(y_train),
            "validation": len(y_val),
            "test": len(y_test),
        },
        "temporal_length": int(X_train.shape[2]),
        "feature_mode": feature_mode,
        "input_channels": 7 if feature_mode == "coords_velocity_speed" else 3,
        "balanced_sampler": balanced_sampler,
        "split_audit": split_audit,
        "signer_counts": signer_counts,
        "class_counts_by_split": class_counts_by_split,
    }
    return loaders, data


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []
    preds = []
    targets = []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        losses.append(float(loss.item()))
        preds.extend(torch.argmax(logits, dim=1).detach().cpu().numpy())
        targets.extend(y_batch.detach().cpu().numpy())

    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": accuracy_score(targets, preds) if targets else 0.0,
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0) if targets else 0.0,
    }


def evaluate(model, loader, criterion, device):
    model.eval()
    losses = []
    preds = []
    targets = []
    probs = []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            prob = torch.softmax(logits, dim=1)
            losses.append(float(loss.item()))
            preds.extend(torch.argmax(prob, dim=1).cpu().numpy())
            targets.extend(y_batch.cpu().numpy())
            probs.append(prob.cpu().numpy())

    probs_np = np.vstack(probs) if probs else np.empty((0, 0))
    targets_np = np.asarray(targets, dtype=np.int64)
    top2 = np.argsort(probs_np, axis=1)[:, -2:] if len(probs_np) else np.empty((0, 2), dtype=np.int64)
    top3 = np.argsort(probs_np, axis=1)[:, -3:] if len(probs_np) else np.empty((0, 3), dtype=np.int64)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": accuracy_score(targets, preds) if targets else 0.0,
        "top2_accuracy": float(np.mean([target in row for target, row in zip(targets_np, top2)])) if len(targets_np) else 0.0,
        "top3_accuracy": float(np.mean([target in row for target, row in zip(targets_np, top3)])) if len(targets_np) else 0.0,
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0) if targets else 0.0,
        "preds": np.asarray(preds, dtype=np.int64),
        "targets": targets_np,
        "probs": probs_np,
    }


def class_weights(y_train, num_classes):
    counts = np.bincount(y_train, minlength=num_classes)
    weights = len(y_train) / (num_classes * np.maximum(counts, 1))
    return np.clip(weights, 0.25, 6.0), counts


def save_class_map(out_dir, idx_to_label):
    with open(os.path.join(out_dir, "class_map.json"), "w", encoding="utf-8") as f:
        json.dump({str(idx): label for idx, label in sorted(idx_to_label.items())}, f, indent=2)


def write_eval_artifacts(out_dir, split_name, result, idx_to_label):
    class_names = [idx_to_label[i] for i in range(len(idx_to_label))]
    report = classification_report(
        result["targets"],
        result["preds"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    with open(os.path.join(out_dir, f"{split_name}_classification_report.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "f1_score", "support"])
        writer.writeheader()
        for label, values in report.items():
            if isinstance(values, dict):
                writer.writerow({
                    "class": label,
                    "precision": values.get("precision", ""),
                    "recall": values.get("recall", ""),
                    "f1_score": values.get("f1-score", ""),
                    "support": values.get("support", ""),
                })

    cm = confusion_matrix(result["targets"], result["preds"], labels=list(range(len(class_names))))
    confused = []
    for true_idx in range(cm.shape[0]):
        for pred_idx in range(cm.shape[1]):
            if true_idx != pred_idx and cm[true_idx, pred_idx] > 0:
                confused.append((int(cm[true_idx, pred_idx]), idx_to_label[true_idx], idx_to_label[pred_idx]))
    confused.sort(reverse=True)
    with open(os.path.join(out_dir, f"{split_name}_confusions.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["count", "true", "predicted"])
        writer.writeheader()
        for count, true_label, pred_label in confused:
            writer.writerow({"count": count, "true": true_label, "predicted": pred_label})
    return confused[:8]


def normalize_label_text(value):
    return "".join(ch.lower() for ch in str(value).replace(" ", "_") if ch.isalnum() or ch == "_")


def write_label_quality_audit(out_dir, split_name, result, metadata, idx_to_label):
    path = os.path.join(out_dir, f"{split_name}_misclassified_label_quality.csv")
    rows = []
    for idx, (target, pred) in enumerate(zip(result["targets"], result["preds"])):
        if int(target) == int(pred):
            continue
        meta = metadata[idx] if idx < len(metadata) else {}
        filepath = meta.get("filepath", "")
        filename = normalize_label_text(os.path.splitext(os.path.basename(filepath))[0])
        true_label = idx_to_label[int(target)]
        pred_label = idx_to_label[int(pred)]
        rows.append({
            "index": idx,
            "true": true_label,
            "predicted": pred_label,
            "filepath": filepath,
            "valid_frame_count": meta.get("valid_frame_count", ""),
            "filename_contains_true": normalize_label_text(true_label) in filename,
            "filename_contains_predicted": normalize_label_text(pred_label) in filename,
        })
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index",
                "true",
                "predicted",
                "filepath",
                "valid_frame_count",
                "filename_contains_true",
                "filename_contains_predicted",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def choose_raw_video(test_meta):
    for record in test_meta:
        path = record.get("filepath", "")
        if record.get("valid_frame_count", 0) >= 8 and os.path.exists(path):
            return path
    return None


def valid_hand_frame_count(sequence):
    if sequence is None or sequence.ndim != 3 or sequence.shape[1] < 42:
        return 0
    hand_mask = np.linalg.norm(sequence[:, :42, :], axis=-1) > 1e-6
    return int(np.sum(np.any(hand_mask, axis=1)))


def format_raw_video_tensor(sequence, temporal_length, feature_mode):
    normalized = normalize_skeleton(sequence)
    tensor = np.expand_dims(normalized, axis=-1)
    tensor = np.transpose(tensor, (2, 0, 1, 3))
    tensor = np.expand_dims(tensor, axis=0)
    tensor = resample_temporal_axis(tensor, temporal_length)
    sample = torch.tensor(tensor[0], dtype=torch.float32)
    return add_motion_features_tensor(sample, feature_mode).unsqueeze(0)


def predict_raw_video(video_path, model, idx_to_label, temporal_length, device, threshold=0.70, margin=0.10, min_valid_frames=8, feature_mode="coords"):
    if not video_path or not os.path.exists(video_path):
        return {"status": "NOT TESTED", "reason": "No valid test raw video found."}

    sequence = process_video(video_path)
    valid_frames = valid_hand_frame_count(sequence)
    total_frames = int(sequence.shape[0]) if sequence is not None and sequence.ndim == 3 else 0
    if valid_frames < min_valid_frames:
        return {
            "status": "NO RELIABLE HAND MOTION DETECTED",
            "video": os.path.basename(video_path),
            "total_frames": total_frames,
            "valid_frame_count": valid_frames,
            "min_valid_frames": min_valid_frames,
        }

    tensor = format_raw_video_tensor(sequence, temporal_length, feature_mode).to(device)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    top_idx = np.argsort(probs)[::-1][:3]
    top3 = [{"sign": idx_to_label[int(idx)], "confidence": float(probs[idx])} for idx in top_idx]
    top1_conf = top3[0]["confidence"]
    top2_conf = top3[1]["confidence"] if len(top3) > 1 else 0.0
    top_margin = top1_conf - top2_conf
    uncertain = top1_conf < threshold or top_margin < margin
    return {
        "status": "UNKNOWN / UNSURE" if uncertain else "CONFIDENT",
        "video": os.path.basename(video_path),
        "prediction": "UNKNOWN / UNSURE" if uncertain else top3[0]["sign"],
        "confidence": top1_conf,
        "top1_top2_margin": top_margin,
        "threshold": threshold,
        "margin_threshold": margin,
        "total_frames": total_frames,
        "valid_frame_count": valid_frames,
        "top3": top3,
    }


def build_model(model_size, num_classes, dropout, in_channels=3):
    if model_size == "tiny":
        return TinyMotionSTGCN(
            in_channels=in_channels,
            num_class=num_classes,
            graph_args=None,
            edge_importance_weighting=True,
            dropout=dropout,
        )
    return CompactMotionSTGCN(
        in_channels=in_channels,
        num_class=num_classes,
        graph_args=None,
        edge_importance_weighting=True,
        dropout=dropout,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.40)
    parser.add_argument("--label-smoothing", type=float, default=0.08)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--gap-penalty", type=float, default=0.50)
    parser.add_argument("--model-size", choices=["tiny", "compact"], default="tiny")
    parser.add_argument("--temporal-length", type=int, default=32)
    parser.add_argument("--feature-mode", choices=["coords", "coords_velocity_speed"], default="coords")
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--out-dir", type=str, default=OUT_DIR)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--research-only",
        action="store_true",
        help="Allow non-signer-independent data but permanently mark the run non-deployable.",
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    os.makedirs(args.out_dir, exist_ok=True)
    config_path = os.path.join(args.out_dir, "training_config.json")
    checkpoint_name = BEST_CHECKPOINT_NAME
    if args.eval_only and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            existing_config = json.load(f)
        args.temporal_length = int(existing_config.get("temporal_length", args.temporal_length))
        args.feature_mode = existing_config.get("motion_features", args.feature_mode)
        args.dropout = float(existing_config.get("dropout", args.dropout))
        args.model_size = "tiny" if existing_config.get("model") == "TinyMotionSTGCN" else "compact"
        checkpoint_name = existing_config.get("checkpoint_file", "motion_stgcn_grouped_v2_best.pth")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loaders, data = make_loaders(
        args.batch_size,
        args.temporal_length,
        args.feature_mode,
        args.balanced_sampler,
        research_only=args.research_only,
    )
    num_classes = len(data["idx_to_label"])
    weights, counts = class_weights(data["y_train"], num_classes)
    split_mode = data["split_audit"].get("mode") or (
        "authoritative_signer_held_out"
        if data["split_audit"].get("signer_independent", False)
        else "research_session_grouped"
    )
    if not args.eval_only:
        save_class_map(args.out_dir, data["idx_to_label"])

    if not args.eval_only:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump({
                "dataset": "data/processed/graphs/*_motion_data.npy",
                "split_method": split_mode,
                "signer_independent": bool(data["split_audit"].get("signer_independent", False)),
                "signer_ids": data["split_audit"].get("signer_id_source", "unknown"),
                "normalization": "masked normalize_skeleton; zero missing/padded frames preserved",
                "augmentation": "training only; mask-aware rotation/scale/translation/noise, temporal warp/shift, landmark and frame dropout; no left-right mirroring",
                "motion_features": args.feature_mode,
                "model": "TinyMotionSTGCN" if args.model_size == "tiny" else "CompactMotionSTGCN",
                "dropout": args.dropout,
                "batch_size": args.batch_size,
                "temporal_length": data["temporal_length"],
                "input_channels": data["input_channels"],
                "balanced_sampler": args.balanced_sampler,
                "label_smoothing": args.label_smoothing,
                "weight_decay": args.weight_decay,
                "generalization_gap_penalty": args.gap_penalty,
                "class_weight_cap": 6.0,
                "device": str(device),
                "split_sizes": data["split_sizes"],
                "signer_counts": data["signer_counts"],
                "class_counts_by_split": data["class_counts_by_split"],
                "class_counts": {data["idx_to_label"][i]: int(counts[i]) for i in range(num_classes)},
                "checkpoint_file": checkpoint_name,
                "release_eligible_data": not args.research_only,
            }, f, indent=2)

    model = build_model(args.model_size, num_classes, args.dropout, in_channels=data["input_channels"]).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=args.label_smoothing,
    )
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    best_path = os.path.join(args.out_dir, checkpoint_name)

    best_val_f1 = 0.0
    best_generalization_score = float("-inf")
    best_epoch = 0

    if not args.eval_only:
        log_path = os.path.join(args.out_dir, "training_log.csv")
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "learning_rate",
                    "train_loss",
                    "train_accuracy",
                    "train_macro_f1",
                    "train_clean_accuracy",
                    "train_clean_macro_f1",
                    "validation_loss",
                    "validation_accuracy",
                    "validation_macro_f1",
                    "train_validation_f1_gap",
                    "generalization_score",
                ],
            )
            writer.writeheader()
            stale_epochs = 0
            for epoch in range(1, args.epochs + 1):
                train_metrics = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
                train_clean_metrics = evaluate(model, loaders["train_eval"], criterion, device)
                val_metrics = evaluate(model, loaders["validation"], criterion, device)
                f1_gap = max(0.0, train_clean_metrics["macro_f1"] - val_metrics["macro_f1"])
                generalization_score = val_metrics["macro_f1"] - args.gap_penalty * f1_gap
                scheduler.step(generalization_score)
                lr = optimizer.param_groups[0]["lr"]

                writer.writerow({
                    "epoch": epoch,
                    "learning_rate": lr,
                    "train_loss": train_metrics["loss"],
                    "train_accuracy": train_metrics["accuracy"],
                    "train_macro_f1": train_metrics["macro_f1"],
                    "train_clean_accuracy": train_clean_metrics["accuracy"],
                    "train_clean_macro_f1": train_clean_metrics["macro_f1"],
                    "validation_loss": val_metrics["loss"],
                    "validation_accuracy": val_metrics["accuracy"],
                    "validation_macro_f1": val_metrics["macro_f1"],
                    "train_validation_f1_gap": f1_gap,
                    "generalization_score": generalization_score,
                })
                f.flush()

                improved = generalization_score > best_generalization_score
                if improved:
                    best_val_f1 = val_metrics["macro_f1"]
                    best_generalization_score = generalization_score
                    best_epoch = epoch
                    stale_epochs = 0
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "best_validation_macro_f1": best_val_f1,
                        "best_generalization_score": best_generalization_score,
                        "num_classes": num_classes,
                        "model": "TinyMotionSTGCN" if args.model_size == "tiny" else "CompactMotionSTGCN",
                        "temporal_length": data["temporal_length"],
                        "feature_mode": args.feature_mode,
                        "input_channels": data["input_channels"],
                    }, best_path)
                else:
                    stale_epochs += 1

                print(
                    f"Epoch {epoch} - LR {lr:.6f} - "
                    f"Train aug loss {train_metrics['loss']:.4f} acc {train_metrics['accuracy']:.4f} f1 {train_metrics['macro_f1']:.4f} - "
                    f"Train clean f1 {train_clean_metrics['macro_f1']:.4f} - "
                    f"Val loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.4f} f1 {val_metrics['macro_f1']:.4f} - "
                    f"Gap {f1_gap:.4f} score {generalization_score:.4f}"
                )

                if stale_epochs >= args.patience:
                    print(f"Early stopping after {args.patience} stale epochs.")
                    break

    if not os.path.exists(best_path):
        raise FileNotFoundError(f"No best checkpoint found at {best_path}")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    best_val_f1 = float(checkpoint.get("best_validation_macro_f1", best_val_f1))
    best_generalization_score = float(checkpoint.get("best_generalization_score", best_generalization_score))
    best_epoch = int(checkpoint.get("epoch", best_epoch))

    eval_results = {}
    validation_confusions = []
    test_confusions = []
    for split, loader_name in [("train", "train_eval"), ("validation", "validation"), ("test", "test")]:
        result = evaluate(model, loaders[loader_name], criterion, device)
        eval_results[split] = {
            "loss": result["loss"],
            "accuracy": result["accuracy"],
            "top2_accuracy": result["top2_accuracy"],
            "top3_accuracy": result["top3_accuracy"],
            "macro_f1": result["macro_f1"],
            "samples": int(len(result["targets"])),
        }
        if split == "validation":
            validation_confusions = write_eval_artifacts(args.out_dir, split, result, data["idx_to_label"])
            write_label_quality_audit(args.out_dir, split, result, data["val_meta"], data["idx_to_label"])
        elif split == "test":
            test_confusions = write_eval_artifacts(args.out_dir, split, result, data["idx_to_label"])

    raw_video_status = {"status": "NOT TESTED", "reason": "No valid test raw video found."}
    raw_video = choose_raw_video(data["test_meta"])
    if raw_video:
        raw_video_status = predict_raw_video(
            raw_video,
            model,
            data["idx_to_label"],
            data["temporal_length"],
            device,
            feature_mode=data["feature_mode"],
        )

    if not np.isfinite(best_generalization_score):
        validation_gap = max(
            0.0,
            eval_results["train"]["macro_f1"] - eval_results["validation"]["macro_f1"],
        )
        best_generalization_score = (
            eval_results["validation"]["macro_f1"] - args.gap_penalty * validation_gap
        )
    train_test_gap = eval_results["train"]["accuracy"] - eval_results["test"]["accuracy"]
    release_gates = {
        "authoritative_signer_held_out": bool(data["split_audit"].get("signer_independent", False)),
        "test_top1_at_least_0_90": eval_results["test"]["accuracy"] >= 0.90,
        "test_top3_at_least_0_96": eval_results["test"]["top3_accuracy"] >= 0.96,
        "test_macro_f1_at_least_0_85": eval_results["test"]["macro_f1"] >= 0.85,
        "train_test_top1_gap_at_most_0_08": train_test_gap <= 0.08,
    }
    summary = {
        "dataset_used": "deduplicated motion tensors in data/processed/graphs",
        "split_method": split_mode,
        "signer_ids": data["split_audit"].get("signer_id_source", "unknown"),
        "signer_independent": bool(data["split_audit"].get("signer_independent", False)),
        "research_only_run": args.research_only,
        "model_checkpoint": best_path,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_val_f1,
        "best_generalization_score": best_generalization_score,
        "evaluation": eval_results,
        "train_test_top1_gap": train_test_gap,
        "release_gates": release_gates,
        "status": "external_validation_candidate" if all(release_gates.values()) else "research_only",
        "status_note": "Passing these gates still requires genuine external/OOV data, calibration, BIM expert review, and human-factors testing.",
        "validation_confused_classes": [
            {"count": count, "true": true_label, "predicted": pred_label}
            for count, true_label, pred_label in validation_confusions
        ],
        "final_test_confused_classes": [
            {"count": count, "true": true_label, "predicted": pred_label}
            for count, true_label, pred_label in test_confusions
        ],
        "raw_video_inference": raw_video_status,
        "unknown_unsure_threshold": {"confidence": 0.70, "top1_top2_margin": 0.10, "min_valid_frames": 8},
    }
    with open(os.path.join(args.out_dir, "evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
