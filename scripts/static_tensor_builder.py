import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.generalization_utils import array_fingerprint, grouped_split, parse_recording_metadata
from scripts.static_preprocessing import compute_geometric_features, mask_missing_keypoints, preprocess_static_sample


WEAK_CLASSES = {"A", "G", "E", "F", "B", "K", "H", "N", "I"}


def augment_static_tensors(X, y, class_map, seed=42):
    idx_to_class = {v: k for k, v in class_map.items()}
    rng = np.random.default_rng(seed)
    augmented_X = []
    augmented_y = []

    for tensor, label in zip(X, y):
        class_name = idx_to_class[int(label)]
        augmented_X.append(tensor.astype(np.float32))
        augmented_y.append(int(label))

        num_augments = 3 if class_name in WEAK_CLASSES else 1
        for _ in range(num_augments):
            aug_tensor = np.array(tensor, dtype=np.float32, copy=True)
            coords = aug_tensor[..., :3]
            valid_mask = mask_missing_keypoints(coords)

            scale = rng.uniform(0.92, 1.08)
            theta = rng.uniform(-0.20, 0.20)
            jitter = rng.normal(0.0, 0.008, size=coords.shape).astype(np.float32)
            c, s = np.cos(theta), np.sin(theta)
            rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

            if np.any(valid_mask):
                transformed = coords[valid_mask] * scale
                transformed = transformed @ rot_z.T
                transformed = transformed + jitter[valid_mask]
                coords[valid_mask] = transformed
                coords[~valid_mask] = 0.0

            for t in range(aug_tensor.shape[0]):
                aug_tensor[t] = compute_geometric_features(coords[t])

            augmented_X.append(aug_tensor)
            augmented_y.append(int(label))

    return np.asarray(augmented_X, dtype=np.float32), np.asarray(augmented_y, dtype=np.int64)


def _public_record(record):
    return {
        "sample_id": record["sample_id"],
        "label": record["label"],
        "source_type": record.get("source_type", "unknown"),
        "source_path": record.get("source_path", ""),
        "num_frames": record.get("num_frames", 0),
        "handedness": record.get("handedness", "unknown"),
        "source_group": record.get("source_group", ""),
        "near_duplicate_group": record.get("near_duplicate_group", ""),
        "exact_fingerprint": record.get("exact_fingerprint", ""),
    }


def _load_clean_records(landmarks_dir, target_frames=1):
    json_files = sorted(glob.glob(os.path.join(landmarks_dir, "*.json")))
    stats = {
        "metadata_files": len(json_files),
        "loaded": 0,
        "valid": 0,
        "invalid_missing_npy": 0,
        "invalid_preprocessing": 0,
        "invalid_nonfinite": 0,
        "exact_duplicates_removed": 0,
        "conflicting_duplicate_labels_removed": 0,
    }
    class_stats = defaultdict(lambda: Counter({"original": 0, "valid": 0, "invalid": 0}))
    raw_records = []
    exact_groups = defaultdict(list)

    for json_path in json_files:
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        label = str(meta["label"])
        sample_id = str(meta["sample_id"])
        class_stats[label]["original"] += 1
        npy_path = os.path.join(landmarks_dir, f"{sample_id}.npy")
        if not os.path.exists(npy_path):
            stats["invalid_missing_npy"] += 1
            class_stats[label]["invalid"] += 1
            continue

        stats["loaded"] += 1
        landmarks = np.load(npy_path)
        processed, handedness = preprocess_static_sample(landmarks, target_frames=target_frames)
        if processed is None or not np.any(mask_missing_keypoints(processed[..., :3])):
            stats["invalid_preprocessing"] += 1
            class_stats[label]["invalid"] += 1
            continue
        if not np.all(np.isfinite(processed)):
            stats["invalid_nonfinite"] += 1
            class_stats[label]["invalid"] += 1
            continue

        exact_fingerprint = array_fingerprint(processed, decimals=5)
        near_fingerprint = array_fingerprint(processed, decimals=2)
        source_path = meta.get("source_path", "")
        recording = parse_recording_metadata(source_path, label)

        record = {
            "sample_id": sample_id,
            "label": label,
            "source_type": meta.get("source_type", "unknown"),
            "source_path": source_path,
            "num_frames": int(meta.get("num_frames", 0)),
            "handedness": handedness,
            "source_group": recording["session_group"],
            "near_duplicate_group": f"{label}|near:{near_fingerprint}",
            "split_group": f"{label}|near:{near_fingerprint}",
            "exact_fingerprint": exact_fingerprint,
            "processed": processed.astype(np.float32),
        }
        raw_records.append(record)
        exact_groups[exact_fingerprint].append(record)

    kept_records = []
    for records in exact_groups.values():
        labels = {record["label"] for record in records}
        if len(labels) > 1:
            stats["conflicting_duplicate_labels_removed"] += len(records)
            for record in records:
                class_stats[record["label"]]["invalid"] += 1
            continue
        kept_records.append(records[0])
        if len(records) > 1:
            stats["exact_duplicates_removed"] += len(records) - 1

    for record in kept_records:
        stats["valid"] += 1
        class_stats[record["label"]]["valid"] += 1

    near_group_counts = Counter(record["near_duplicate_group"] for record in kept_records)
    stats["near_duplicate_groups"] = sum(1 for count in near_group_counts.values() if count > 1)
    stats["class_stats"] = {label: dict(counts) for label, counts in sorted(class_stats.items())}
    return kept_records, stats


def _save_split(path, records, tensor_count=None):
    payload = {
        "original_count": len(records),
        "tensor_count": int(tensor_count if tensor_count is not None else len(records)),
        "records": [_public_record(record) for record in records],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def build_static_tensors(
    landmarks_dir,
    processed_dir,
    splits_dir,
    outputs_dir,
    audit_dir,
    file_prefix="static",
    class_map_name="static_class_map.json",
    feature_config_name="static_feature_config.json",
    target_frames=1,
    seed=42,
):
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(splits_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    os.makedirs(audit_dir, exist_ok=True)

    records, stats = _load_clean_records(landmarks_dir, target_frames=target_frames)
    if not records:
        print("No valid static records after cleaning.")
        return None

    class_map = {label: idx for idx, label in enumerate(sorted({record["label"] for record in records}))}
    labels = np.asarray([class_map[record["label"]] for record in records], dtype=np.int64)
    data = np.asarray([record["processed"] for record in records], dtype=np.float32)

    split_records = grouped_split(records, group_key="split_group", label_key="label", seed=seed)
    train_records = split_records["train"]
    val_records = split_records["validation"]
    test_records = split_records["test"]

    def tensors_for(selected_records):
        X = np.asarray([record["processed"] for record in selected_records], dtype=np.float32)
        y = np.asarray([class_map[record["label"]] for record in selected_records], dtype=np.int64)
        return X, y

    X_train_base, y_train_base = tensors_for(train_records)
    X_val, y_val = tensors_for(val_records)
    X_test, y_test = tensors_for(test_records)
    X_train, y_train = augment_static_tensors(X_train_base, y_train_base, class_map, seed=seed)

    np.save(os.path.join(processed_dir, f"{file_prefix}_train_data.npy"), X_train)
    np.save(os.path.join(processed_dir, f"{file_prefix}_train_labels.npy"), y_train)
    np.save(os.path.join(processed_dir, f"{file_prefix}_validation_data.npy"), X_val)
    np.save(os.path.join(processed_dir, f"{file_prefix}_validation_labels.npy"), y_val)
    np.save(os.path.join(processed_dir, f"{file_prefix}_test_data.npy"), X_test)
    np.save(os.path.join(processed_dir, f"{file_prefix}_test_labels.npy"), y_test)

    _save_split(os.path.join(splits_dir, f"{file_prefix}_train_split.json"), train_records, tensor_count=len(y_train))
    _save_split(os.path.join(splits_dir, f"{file_prefix}_validation_split.json"), val_records)
    _save_split(os.path.join(splits_dir, f"{file_prefix}_test_split.json"), test_records)

    with open(os.path.join(outputs_dir, class_map_name), "w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2)

    checkpoint_dir = os.path.join(outputs_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    feature_config = {
        "preprocessing_version": "v4_masked_grouped_split",
        "input_channels": 4,
        "target_frames": target_frames,
        "landmark_node_convention": "50_nodes_21RH_21LH_8POSE",
        "handedness_normalization": "Left-only samples mirrored into the right-hand segment; right-only and two-hand samples preserved.",
        "normalization": "Per-sample masked centering/scaling; no train/validation/test fitted scaler is used.",
        "augmentation": "Train split only; valid keypoints only; missing zero masks preserved.",
        "checkpoint_metric": "validation_macro_f1",
    }
    with open(os.path.join(checkpoint_dir, feature_config_name), "w", encoding="utf-8") as f:
        json.dump(feature_config, f, indent=2)

    stats.update(
        {
            "classes": len(class_map),
            "split_counts": {
                "train_original": len(train_records),
                "train_tensor_after_augmentation": len(y_train),
                "validation": len(val_records),
                "test": len(test_records),
            },
            "class_map": class_map,
        }
    )
    with open(os.path.join(audit_dir, f"{file_prefix}_cleaning_audit.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Built {file_prefix} tensors.")
    print(f"  Train originals/tensors: {len(train_records)}/{len(y_train)}")
    print(f"  Validation: {len(val_records)}")
    print(f"  Test: {len(test_records)}")
    print(f"  Exact duplicates removed: {stats['exact_duplicates_removed']}")
    print(f"  Near-duplicate groups kept together: {stats['near_duplicate_groups']}")
    return data, labels, split_records
