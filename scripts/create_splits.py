import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.generalization_utils import enrich_item_with_recording_metadata, grouped_split, split_overlap_counts
from scripts.landmark_paths import resolve_landmark_path


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_FILE = os.path.join(ROOT, "data", "processed", "indexes", "dataset_index.json")
TRAIN_SPLIT = os.path.join(ROOT, "data", "splits", "train_split.json")
VAL_SPLIT = os.path.join(ROOT, "data", "splits", "validation_split.json")
TEST_SPLIT = os.path.join(ROOT, "data", "splits", "test_split.json")
SPLIT_AUDIT = os.path.join(ROOT, "outputs", "technical_artifacts", "motion_split_audit.json")
DEFAULT_MANIFEST = os.path.join(ROOT, "data", "metadata", "signer_manifest.csv")
DEFAULT_TEMPLATE = os.path.join(ROOT, "data", "metadata", "signer_manifest_template.csv")
SPLIT_NAMES = ("train", "validation", "test")
REQUIRED_MANIFEST_FIELDS = {"filepath", "label", "signer_id", "split", "review_status"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _absolute_path(path):
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    return os.path.normcase(os.path.abspath(os.path.normpath(path)))


def _file_sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_utc_timestamp(value):
    if not value.endswith("Z"):
        return False
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        return False
    return True


def _processed_landmark_path(item):
    allow_legacy = item.get("signer_id_source") != "collection_directory_pending_review"
    return resolve_landmark_path(item, allow_legacy=allow_legacy)


def _load_processed_index():
    if not os.path.exists(INDEX_FILE):
        raise FileNotFoundError("Index not found. Run build_index.py first.")
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        index = json.load(f)

    processed = []
    for item in index:
        landmark_path = _processed_landmark_path(item)
        if not os.path.exists(landmark_path):
            continue
        enriched = enrich_item_with_recording_metadata(item)
        enriched["landmark_path"] = landmark_path
        processed.append(enriched)
    if not processed:
        raise RuntimeError("No processed landmark files found. Run extract_landmarks.py first.")
    return processed


def _write_split(path, items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def _write_audit(audit):
    os.makedirs(os.path.dirname(SPLIT_AUDIT), exist_ok=True)
    with open(SPLIT_AUDIT, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)


def write_manifest_template(path=DEFAULT_TEMPLATE):
    processed = _load_processed_index()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fieldnames = [
        "filepath",
        "label",
        "signer_id",
        "session_id",
        "site_id",
        "split",
        "review_status",
        "reviewer_id",
        "reviewed_at_utc",
        "content_sha256",
        "heuristic_signer_id",
        "notes",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in sorted(processed, key=lambda row: _absolute_path(row["filepath"])):
            writer.writerow(
                {
                    "filepath": os.path.relpath(_absolute_path(item["filepath"]), ROOT),
                    "label": item["label"],
                    "signer_id": "",
                    "session_id": "",
                    "site_id": item.get("site_id", item.get("source", "")),
                    "split": "",
                    "review_status": "pending",
                    "reviewer_id": "",
                    "reviewed_at_utc": "",
                    "content_sha256": "",
                    "heuristic_signer_id": item.get("signer_id", "unknown"),
                    "notes": "",
                }
            )
    print(f"Signer manifest template written to {path}")
    print("A human or authoritative dataset source must fill signer_id, split, and review_status=approved.")


def _read_manifest(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Authoritative signer manifest not found: {path}. "
            "Run create_splits.py --write-template, verify identities, then save it as signer_manifest.csv."
        )
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing_fields = REQUIRED_MANIFEST_FIELDS - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(f"Signer manifest is missing fields: {sorted(missing_fields)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Signer manifest is empty.")
    return rows


def _validate_authoritative_rows(
    rows,
    processed,
    signer_minimums=None,
    min_sessions_per_signer_label=1,
    require_session_ids=False,
    require_integrity=False,
    require_reviewer=False,
):
    signer_minimums = signer_minimums or {"train": 1, "validation": 1, "test": 1}
    index_by_path = {_absolute_path(item["filepath"]): item for item in processed}
    records = []
    errors = []
    seen_paths = set()
    signer_splits = defaultdict(set)
    content_hash_paths = defaultdict(list)

    for line_number, row in enumerate(rows, start=2):
        filepath = str(row.get("filepath", "")).strip()
        label = str(row.get("label", "")).strip()
        signer_id = str(row.get("signer_id", "")).strip()
        split = str(row.get("split", "")).strip().lower()
        review_status = str(row.get("review_status", "")).strip().lower()
        session_id = str(row.get("session_id", "")).strip() or "unknown"
        content_sha256 = str(row.get("content_sha256", "")).strip().lower()
        reviewer_id = str(row.get("reviewer_id", "")).strip()
        reviewed_at_utc = str(row.get("reviewed_at_utc", "")).strip()

        if not filepath:
            errors.append(f"line {line_number}: filepath is empty")
            continue
        normalized_path = _absolute_path(filepath)
        if normalized_path in seen_paths:
            errors.append(f"line {line_number}: duplicate filepath {filepath}")
            continue
        seen_paths.add(normalized_path)

        item = index_by_path.get(normalized_path)
        if item is None:
            errors.append(f"line {line_number}: filepath is not in the processed index: {filepath}")
            continue
        if label != str(item.get("label", "")):
            errors.append(f"line {line_number}: label {label!r} does not match index label {item.get('label')!r}")
        if not signer_id or signer_id.lower() == "unknown":
            errors.append(f"line {line_number}: signer_id must be authoritative and non-empty")
        if split not in SPLIT_NAMES:
            errors.append(f"line {line_number}: split must be one of {SPLIT_NAMES}")
        if review_status != "approved":
            errors.append(f"line {line_number}: review_status must be approved")
        if require_session_ids and session_id == "unknown":
            errors.append(f"line {line_number}: session_id is required")
        if require_integrity:
            if not SHA256_RE.fullmatch(content_sha256):
                errors.append(f"line {line_number}: content_sha256 must be a lowercase SHA-256 digest")
            elif _file_sha256(normalized_path) != content_sha256:
                errors.append(f"line {line_number}: content_sha256 does not match the recording")
            else:
                content_hash_paths[content_sha256].append(filepath)
        if require_reviewer:
            if not reviewer_id:
                errors.append(f"line {line_number}: reviewer_id is required")
            if not _valid_utc_timestamp(reviewed_at_utc):
                errors.append(f"line {line_number}: reviewed_at_utc must be an ISO-8601 UTC timestamp ending in Z")
        if errors and errors[-1].startswith(f"line {line_number}:"):
            continue

        signer_splits[signer_id].add(split)
        record = dict(item)
        record.update(
            {
                "signer_id": signer_id,
                "session_id": session_id,
                "signer_group": signer_id,
                "session_group": f"{signer_id}|session:{session_id}",
                "split_group": signer_id,
                "signer_id_source": "authoritative_manifest",
                "review_status": "approved",
                "content_sha256": content_sha256,
                "reviewer_id": reviewer_id,
                "reviewed_at_utc": reviewed_at_utc,
                "assigned_split": split,
            }
        )
        records.append(record)

    for signer_id, splits in signer_splits.items():
        if len(splits) > 1:
            errors.append(f"signer {signer_id!r} appears in multiple splits: {sorted(splits)}")
    for content_sha256, filepaths in content_hash_paths.items():
        if len(filepaths) > 1:
            errors.append(
                f"content SHA-256 {content_sha256} is reused by {len(filepaths)} manifest rows: {filepaths[:5]}"
            )

    split_records = {
        split: [record for record in records if record["assigned_split"] == split]
        for split in SPLIT_NAMES
    }
    all_labels = sorted({record["label"] for record in records})
    for split, split_items in split_records.items():
        present = {record["label"] for record in split_items}
        missing = sorted(set(all_labels) - present)
        if not split_items:
            errors.append(f"split {split!r} is empty")
        if missing:
            errors.append(f"split {split!r} is missing {len(missing)} labels: {missing[:10]}")

    class_signers = defaultdict(set)
    class_split_signers = defaultdict(set)
    signer_label_sessions = defaultdict(set)
    for record in records:
        class_signers[record["label"]].add(record["signer_id"])
        class_split_signers[(record["label"], record["assigned_split"])].add(record["signer_id"])
        signer_label_sessions[(record["label"], record["signer_id"])].add(record["session_id"])
    for label in sorted(class_signers):
        for split, minimum in signer_minimums.items():
            actual = len(class_split_signers[(label, split)])
            if actual < minimum:
                errors.append(
                    f"label {label!r} has {actual} {split} signers; at least {minimum} are required"
                )
    weak_sessions = [
        (label, signer, len(sessions))
        for (label, signer), sessions in sorted(signer_label_sessions.items())
        if len(sessions) < min_sessions_per_signer_label
    ]
    if weak_sessions:
        errors.append(
            f"{len(weak_sessions)} signer/label pairs have fewer than "
            f"{min_sessions_per_signer_label} sessions: {weak_sessions[:10]}"
        )

    if errors:
        preview = "\n- ".join(errors[:30])
        remainder = f"\n... and {len(errors) - 30} more errors" if len(errors) > 30 else ""
        raise ValueError(f"Signer manifest validation failed:\n- {preview}{remainder}")
    return split_records


def create_authoritative_splits(manifest_path=DEFAULT_MANIFEST):
    processed = _load_processed_index()
    rows = _read_manifest(manifest_path)
    split_records = _validate_authoritative_rows(
        rows,
        processed,
        signer_minimums={"train": 5, "validation": 2, "test": 2},
        min_sessions_per_signer_label=2,
        require_session_ids=True,
        require_integrity=True,
        require_reviewer=True,
    )
    signer_overlaps = split_overlap_counts(split_records, "signer_group")
    if signer_overlaps:
        raise RuntimeError(f"Internal error: signer overlap remains: {signer_overlaps}")

    _write_split(TRAIN_SPLIT, split_records["train"])
    _write_split(VAL_SPLIT, split_records["validation"])
    _write_split(TEST_SPLIT, split_records["test"])
    with open(manifest_path, "rb") as f:
        manifest_sha256 = hashlib.sha256(f.read()).hexdigest()

    audit = {
        "mode": "authoritative_signer_held_out",
        "group_key": "signer_group",
        "signer_independent": True,
        "signer_id_source": "authoritative_manifest",
        "manifest": os.path.relpath(os.path.abspath(manifest_path), ROOT),
        "manifest_sha256": manifest_sha256,
        "total_processed_items_available": len(processed),
        "total_manifest_items_used": sum(len(items) for items in split_records.values()),
        "split_counts": {split: len(items) for split, items in split_records.items()},
        "signer_counts": {
            split: len({item["signer_group"] for item in items})
            for split, items in split_records.items()
        },
        "class_counts": {
            split: dict(Counter(item["label"] for item in items))
            for split, items in split_records.items()
        },
        "split_group_overlap_count": 0,
        "split_group_overlaps": {},
        "signer_group_overlap_count": 0,
        "signer_group_overlaps": {},
        "production_data_candidate": True,
        "minimum_signers_per_class": {"train": 5, "validation": 2, "test": 2},
        "minimum_sessions_per_signer_class": 2,
    }
    _write_audit(audit)
    print("Created authoritative signer-held-out splits.")
    print(json.dumps(audit["split_counts"], indent=2))
    return audit


def create_research_splits():
    processed = _load_processed_index()
    for item in processed:
        item["split_group"] = item["session_group"]
    split_records = grouped_split(processed, group_key="split_group", label_key="label", seed=42)
    _write_split(TRAIN_SPLIT, split_records["train"])
    _write_split(VAL_SPLIT, split_records["validation"])
    _write_split(TEST_SPLIT, split_records["test"])

    overlaps = split_overlap_counts(split_records, "split_group")
    signer_overlaps = split_overlap_counts(split_records, "signer_group")
    audit = {
        "mode": "research_session_grouped",
        "group_key": "session_group",
        "signer_independent": False,
        "signer_id_source": "filename_heuristic_pending_human_validation",
        "total_processed_items": len(processed),
        "split_counts": {split: len(items) for split, items in split_records.items()},
        "class_counts": {
            split: dict(Counter(item["label"] for item in items))
            for split, items in split_records.items()
        },
        "split_group_overlap_count": len(overlaps),
        "split_group_overlaps": overlaps,
        "signer_group_overlap_count": len(signer_overlaps),
        "signer_group_overlaps": signer_overlaps,
        "production_data_candidate": False,
    }
    _write_audit(audit)
    print("Created research-only session-grouped splits.")
    print("These splits must not be used for a real-world readiness claim.")
    return audit


def main():
    parser = argparse.ArgumentParser(description="Create motion splits without signer leakage.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--write-template", action="store_true")
    parser.add_argument("--template-output", default=DEFAULT_TEMPLATE)
    parser.add_argument(
        "--research-only",
        action="store_true",
        help="Explicitly allow the legacy heuristic session split. It is never production evidence.",
    )
    args = parser.parse_args()

    if args.write_template:
        write_manifest_template(args.template_output)
    elif args.research_only:
        create_research_splits()
    else:
        create_authoritative_splits(args.manifest)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
