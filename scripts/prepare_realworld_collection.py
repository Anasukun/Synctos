"""Create an integrity-checked signer manifest from explicitly structured recordings."""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_COLLECTION_ROOT = os.path.join(ROOT, "data", "raw", "realworld")
DEFAULT_REVIEW_CSV = os.path.join(ROOT, "data", "metadata", "collection_review.csv")
DEFAULT_MANIFEST = os.path.join(ROOT, "data", "metadata", "signer_manifest.csv")
DEFAULT_REPORT = os.path.join(ROOT, "outputs", "technical_artifacts", "collection_coverage.json")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}
SPLITS = ("train", "validation", "test")
MIN_SIGNERS = {"train": 5, "validation": 2, "test": 2}
MIN_SESSIONS = 2
TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
REVIEW_FIELDS = (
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
    "bytes",
    "frames",
    "fps",
    "duration_seconds",
    "width",
    "height",
    "quality_status",
    "quality_issues",
    "notes",
)
HUMAN_FIELDS = ("split", "review_status", "reviewer_id", "reviewed_at_utc", "notes")


def _absolute(path):
    return os.path.abspath(os.path.normpath(path if os.path.isabs(path) else os.path.join(ROOT, path)))


def _relative(path):
    return os.path.relpath(_absolute(path), ROOT)


def _validate_token(value, field):
    if not TOKEN_RE.fullmatch(value):
        raise ValueError(
            f"{field} {value!r} is invalid; use 1-64 letters, digits, dots, underscores, or hyphens"
        )


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path):
    capture = cv2.VideoCapture(path)
    opened = capture.isOpened()
    decodable, _ = capture.read() if opened else (False, None)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    fps = float(capture.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    capture.release()
    duration = frames / fps if fps > 0 else 0.0
    issues = []
    if not opened or not decodable:
        issues.append("unreadable_video")
    if frames < 16:
        issues.append("fewer_than_16_frames")
    if fps < 8 or fps > 120:
        issues.append("fps_outside_8_to_120")
    if width < 320 or height < 240:
        issues.append("resolution_below_320x240")
    if duration < 0.3 or duration > 20:
        issues.append("duration_outside_0.3_to_20_seconds")
    return {
        "frames": frames,
        "fps": round(fps, 4),
        "duration_seconds": round(duration, 4),
        "width": width,
        "height": height,
        "quality_status": "pass" if not issues else "fail",
        "quality_issues": ";".join(issues),
    }


def discover_recordings(collection_root=DEFAULT_COLLECTION_ROOT, probe_fn=probe_video):
    collection_root = _absolute(collection_root)
    if not os.path.isdir(collection_root):
        raise FileNotFoundError(
            f"Collection root not found: {collection_root}. Expected site/signer/session/label/video files."
        )

    rows = []
    errors = []
    paths = sorted(
        (path for path in Path(collection_root).rglob("*") if path.is_file() and path.suffix.casefold() in VIDEO_EXTENSIONS),
        key=lambda path: str(path).casefold(),
    )
    if not paths:
        raise FileNotFoundError(f"No videos found under {collection_root}")

    for path in paths:
        relative_parts = path.relative_to(collection_root).parts
        if len(relative_parts) != 5:
            errors.append(
                f"{path}: expected site/signer/session/label/video, got {len(relative_parts)} path components"
            )
            continue
        site_id, signer_id, session_id, label, _ = relative_parts
        try:
            for value, field in (
                (site_id, "site_id"),
                (signer_id, "signer_id"),
                (session_id, "session_id"),
                (label, "label"),
            ):
                _validate_token(value, field)
        except ValueError as exc:
            errors.append(f"{path}: {exc}")
            continue

        row = {
            "filepath": _relative(path),
            "label": label,
            "signer_id": signer_id,
            "session_id": session_id,
            "site_id": site_id,
            "split": "",
            "review_status": "pending",
            "reviewer_id": "",
            "reviewed_at_utc": "",
            "content_sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "notes": "",
        }
        row.update(probe_fn(str(path)))
        rows.append(row)

    by_digest = defaultdict(list)
    for row in rows:
        by_digest[row["content_sha256"]].append(row)
    for duplicate_rows in by_digest.values():
        if len(duplicate_rows) < 2:
            continue
        for row in duplicate_rows:
            issues = [issue for issue in row["quality_issues"].split(";") if issue]
            issues.append("duplicate_content")
            row["quality_status"] = "fail"
            row["quality_issues"] = ";".join(sorted(set(issues)))
    return rows, errors


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(REVIEW_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Review CSV is missing fields: {sorted(missing)}")
        return list(reader)


def write_review_csv(rows, path=DEFAULT_REVIEW_CSV):
    path = _absolute(path)
    prior = {}
    if os.path.exists(path):
        for row in _read_csv(path):
            prior[(row["filepath"], row["content_sha256"])] = row
    for row in rows:
        previous = prior.get((row["filepath"], row["content_sha256"]))
        if previous:
            for field in HUMAN_FIELDS:
                row[field] = previous.get(field, "")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _valid_review_timestamp(value):
    if not value.endswith("Z"):
        return False
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        return False
    return True


def build_coverage_report(rows, discovery_errors=None):
    discovery_errors = list(discovery_errors or [])
    status_counts = Counter(row.get("review_status", "").strip().lower() for row in rows)
    approved = [row for row in rows if row.get("review_status", "").strip().lower() == "approved"]
    target_labels = sorted({row["label"] for row in rows})
    signer_splits = defaultdict(set)
    class_split_signers = defaultdict(set)
    signer_label_sessions = defaultdict(set)
    for row in approved:
        split = row.get("split", "").strip().lower()
        signer = row["signer_id"]
        signer_splits[signer].add(split)
        class_split_signers[(row["label"], split)].add(signer)
        signer_label_sessions[(row["label"], signer)].add(row["session_id"])

    signer_leakage = {
        signer: sorted(splits)
        for signer, splits in signer_splits.items()
        if len(splits) > 1
    }
    coverage = {}
    coverage_deficits = []
    for label in target_labels:
        coverage[label] = {}
        for split, required in MIN_SIGNERS.items():
            actual = len(class_split_signers[(label, split)])
            coverage[label][split] = {"signers": actual, "required": required}
            if actual < required:
                coverage_deficits.append(
                    {"label": label, "split": split, "missing_signers": required - actual}
                )

    session_deficits = [
        {"label": label, "signer_id": signer, "sessions": len(sessions), "required": MIN_SESSIONS}
        for (label, signer), sessions in sorted(signer_label_sessions.items())
        if len(sessions) < MIN_SESSIONS
    ]
    quality_failures = sum(row.get("quality_status") != "pass" for row in approved)
    pending = status_counts.get("pending", 0) + status_counts.get("", 0)
    invalid_statuses = {
        status: count for status, count in status_counts.items() if status not in {"approved", "rejected", "pending", ""}
    }
    ready = not any(
        (
            discovery_errors,
            pending,
            invalid_statuses,
            signer_leakage,
            quality_failures,
            coverage_deficits,
            session_deficits,
        )
    ) and bool(approved)
    return {
        "mode": "authoritative_collection_review",
        "total_recordings": len(rows),
        "approved_recordings": len(approved),
        "review_status_counts": dict(status_counts),
        "labels": target_labels,
        "label_count": len(target_labels),
        "signer_count": len({row["signer_id"] for row in approved}),
        "site_count": len({row["site_id"] for row in approved}),
        "minimum_signers_per_class": MIN_SIGNERS,
        "minimum_sessions_per_signer_class": MIN_SESSIONS,
        "coverage": coverage,
        "coverage_deficits": coverage_deficits,
        "session_deficits": session_deficits,
        "signer_split_leakage": signer_leakage,
        "approved_quality_failures": quality_failures,
        "discovery_errors": discovery_errors,
        "invalid_review_statuses": invalid_statuses,
        "ready_for_authoritative_split": ready,
    }


def write_report(report, path=DEFAULT_REPORT):
    path = _absolute(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return path


def finalize_manifest(
    collection_root=DEFAULT_COLLECTION_ROOT,
    review_csv=DEFAULT_REVIEW_CSV,
    manifest_path=DEFAULT_MANIFEST,
    report_path=DEFAULT_REPORT,
    probe_fn=probe_video,
):
    discovered, discovery_errors = discover_recordings(collection_root, probe_fn=probe_fn)
    reviewed = _read_csv(_absolute(review_csv))
    current = {row["filepath"]: row for row in discovered}
    review_by_path = {}
    merged_by_path = {}
    errors = list(discovery_errors)

    for line_number, row in enumerate(reviewed, start=2):
        filepath = row.get("filepath", "").strip()
        if filepath in review_by_path:
            errors.append(f"line {line_number}: duplicate filepath {filepath}")
            continue
        review_by_path[filepath] = row
        discovered_row = current.get(filepath)
        if discovered_row is None:
            errors.append(f"line {line_number}: file is no longer in the collection: {filepath}")
            continue
        for field in ("label", "signer_id", "session_id", "site_id", "content_sha256"):
            if row.get(field, "").strip() != str(discovered_row[field]):
                errors.append(f"line {line_number}: {field} does not match the current recording")
        merged = dict(discovered_row)
        for field in HUMAN_FIELDS:
            merged[field] = row.get(field, "")
        merged_by_path[filepath] = merged

    missing_reviews = sorted(set(current) - set(review_by_path))
    if missing_reviews:
        errors.append(f"{len(missing_reviews)} current recordings are missing from the review CSV")

    reviewed_current = [merged_by_path[path] for path in sorted(merged_by_path, key=str.casefold)]
    approved = []
    for line_number, row in enumerate(reviewed_current, start=2):
        status = row.get("review_status", "").strip().lower()
        if status == "rejected":
            continue
        if status != "approved":
            errors.append(f"line {line_number}: review_status must be approved or rejected")
            continue
        split = row.get("split", "").strip().lower()
        if split not in SPLITS:
            errors.append(f"line {line_number}: approved recording needs a valid split")
        reviewer_id = row.get("reviewer_id", "").strip()
        try:
            _validate_token(reviewer_id, "reviewer_id")
        except ValueError as exc:
            errors.append(f"line {line_number}: {exc}")
        if not _valid_review_timestamp(row.get("reviewed_at_utc", "").strip()):
            errors.append(f"line {line_number}: reviewed_at_utc must be an ISO-8601 UTC timestamp ending in Z")
        if row.get("quality_status", "").strip().lower() != "pass":
            errors.append(f"line {line_number}: approved recording failed automated quality checks")
        normalized = dict(row)
        normalized["split"] = split
        normalized["review_status"] = status
        approved.append(normalized)

    report = build_coverage_report(reviewed_current, discovery_errors=errors)
    write_report(report, report_path)
    if errors or not report["ready_for_authoritative_split"]:
        preview = errors[:20] or (
            report["coverage_deficits"][:10] + report["session_deficits"][:10]
        )
        raise ValueError(
            "Collection is not ready for an authoritative manifest: "
            + json.dumps(preview, ensure_ascii=False)
        )

    manifest_fields = (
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
        "notes",
    )
    manifest_path = _absolute(manifest_path)
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(approved, key=lambda row: row["filepath"].casefold()))
    return manifest_path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("scan", "finalize"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--collection-root", default=DEFAULT_COLLECTION_ROOT)
        subparser.add_argument("--review-csv", default=DEFAULT_REVIEW_CSV)
        subparser.add_argument("--report", default=DEFAULT_REPORT)
        if command == "finalize":
            subparser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    if args.command == "scan":
        rows, errors = discover_recordings(args.collection_root)
        review_path = write_review_csv(rows, args.review_csv)
        report = build_coverage_report(rows, errors)
        report_path = write_report(report, args.report)
        print(f"Review CSV: {review_path}")
        print(f"Coverage report: {report_path}")
        print(json.dumps({key: report[key] for key in ("total_recordings", "label_count", "ready_for_authoritative_split")}, indent=2))
        if errors:
            raise ValueError("Collection hierarchy errors: " + "; ".join(errors[:20]))
    else:
        manifest_path, report = finalize_manifest(
            collection_root=args.collection_root,
            review_csv=args.review_csv,
            manifest_path=args.manifest,
            report_path=args.report,
        )
        print(f"Authoritative manifest: {manifest_path}")
        print(json.dumps({"approved_recordings": report["approved_recordings"], "ready": True}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
