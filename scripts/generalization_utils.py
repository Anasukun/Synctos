import hashlib
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np


EPS = 1e-6


def stable_hash(value):
    digest = hashlib.sha1(str(value).encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def array_fingerprint(array, decimals=4):
    rounded = np.round(np.asarray(array, dtype=np.float32), decimals=decimals)
    return hashlib.sha1(rounded.tobytes()).hexdigest()


def keypoint_mask(array, eps=EPS):
    arr = np.asarray(array)
    return np.linalg.norm(arr[..., :3], axis=-1) > eps


def parse_recording_metadata(path, label=None, source=None):
    normalized = os.path.normpath(path or "")
    filename = os.path.basename(normalized)
    stem = os.path.splitext(filename)[0]
    clean_stem = re.sub(r"\s+\(\d+\)$", "", stem).replace(" ", "_")
    tokens = re.findall(r"\d+", clean_stem)

    signer_id = "unknown"
    session_id = "unknown"
    take_id = "unknown"
    if len(tokens) >= 3:
        signer_id, session_id, take_id = tokens[-3], tokens[-2], tokens[-1]
    elif len(tokens) == 2:
        signer_id, session_id = tokens[-2], tokens[-1]
    elif len(tokens) == 1:
        signer_id = tokens[-1]

    source_name = source or "local"
    if not source and normalized:
        parts = normalized.split(os.sep)
        if "raw" in parts:
            raw_index = parts.index("raw")
            if raw_index + 2 < len(parts):
                source_name = parts[raw_index + 2]

    label_part = label or os.path.basename(os.path.dirname(normalized)) or "unknown"
    if signer_id != "unknown" and session_id != "unknown":
        session_group = f"{source_name}|{label_part}|signer:{signer_id}|session:{session_id}"
        signer_group = f"{source_name}|signer:{signer_id}"
    elif signer_id != "unknown":
        session_group = f"{source_name}|{label_part}|signer:{signer_id}"
        signer_group = f"{source_name}|signer:{signer_id}"
    else:
        session_group = f"{source_name}|{label_part}|file:{clean_stem.lower()}"
        signer_group = "unknown"

    return {
        "signer_id": signer_id,
        "session_id": session_id,
        "take_id": take_id,
        "recording_id": f"{source_name}|{label_part}|{clean_stem.lower()}",
        "session_group": session_group,
        "signer_group": signer_group,
    }


def enrich_item_with_recording_metadata(item, path_key="filepath"):
    enriched = dict(item)
    path = enriched.get(path_key) or enriched.get("source_path") or ""
    meta = parse_recording_metadata(path, enriched.get("label"), enriched.get("source"))
    for key, value in meta.items():
        if key not in enriched or enriched.get(key) in (None, "", "unknown"):
            enriched[key] = value
    return enriched


def grouped_split(records, group_key, label_key="label", train_ratio=0.70, val_ratio=0.15, seed=42):
    groups = defaultdict(list)
    for record in records:
        groups[record[group_key]].append(record)

    label_to_groups = defaultdict(list)
    for group_id, group_records in groups.items():
        label = Counter(record[label_key] for record in group_records).most_common(1)[0][0]
        label_to_groups[label].append(group_id)

    split_by_group = {}
    for label, group_ids in sorted(label_to_groups.items()):
        rng = random.Random(seed + stable_hash(label))
        unique_groups = sorted(set(group_ids))
        rng.shuffle(unique_groups)
        n_groups = len(unique_groups)

        if n_groups == 1:
            train_groups, val_groups, test_groups = unique_groups, [], []
        elif n_groups == 2:
            train_groups, val_groups, test_groups = unique_groups[:1], [], unique_groups[1:]
        else:
            n_train = max(1, int(round(train_ratio * n_groups)))
            n_val = max(1, int(round(val_ratio * n_groups)))
            if n_train + n_val >= n_groups:
                n_train = max(1, n_groups - 2)
                n_val = 1
            train_groups = unique_groups[:n_train]
            val_groups = unique_groups[n_train:n_train + n_val]
            test_groups = unique_groups[n_train + n_val:]

        for group_id in train_groups:
            split_by_group[group_id] = "train"
        for group_id in val_groups:
            split_by_group[group_id] = "validation"
        for group_id in test_groups:
            split_by_group[group_id] = "test"

    split_records = {"train": [], "validation": [], "test": []}
    for group_id, group_records in groups.items():
        split_name = split_by_group[group_id]
        split_records[split_name].extend(group_records)

    return split_records


def split_overlap_counts(split_records, key):
    key_to_splits = defaultdict(set)
    for split_name, records in split_records.items():
        for record in records:
            value = record.get(key)
            if value:
                key_to_splits[value].add(split_name)
    return {value: sorted(splits) for value, splits in key_to_splits.items() if len(splits) > 1}
