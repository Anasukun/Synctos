"""Collision-safe paths for extracted MediaPipe landmark tensors."""

import hashlib
import os
import re


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LANDMARKS_OUT = os.path.join(ROOT, "data", "processed", "landmarks")


def _source_key(filepath, root=ROOT):
    absolute = os.path.abspath(os.path.normpath(filepath))
    try:
        relative = os.path.relpath(absolute, root)
    except ValueError:
        relative = absolute
    return relative.replace("\\", "/").casefold()


def canonical_landmark_path(filepath, output_dir=DEFAULT_LANDMARKS_OUT):
    """Return a stable output path derived from the full source path."""
    stem = os.path.splitext(os.path.basename(filepath))[0]
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "sample"
    digest = hashlib.sha256(_source_key(filepath).encode("utf-8")).hexdigest()[:16]
    return os.path.join(output_dir, f"{safe_stem[:80]}__{digest}.npy")


def legacy_landmark_path(filepath, output_dir=DEFAULT_LANDMARKS_OUT):
    return os.path.join(output_dir, os.path.basename(filepath) + ".npy")


def resolve_landmark_path(item, output_dir=DEFAULT_LANDMARKS_OUT, allow_legacy=True):
    """Find an existing tensor, otherwise return its collision-safe destination."""
    stored = item.get("landmark_path")
    if stored:
        stored = stored if os.path.isabs(stored) else os.path.join(ROOT, stored)
        if os.path.exists(stored):
            return os.path.normpath(stored)

    canonical = canonical_landmark_path(item["filepath"], output_dir)
    if os.path.exists(canonical):
        return canonical

    if allow_legacy:
        legacy = legacy_landmark_path(item["filepath"], output_dir)
        if os.path.exists(legacy):
            return legacy
    return canonical
