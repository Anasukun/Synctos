import argparse
import hashlib
import os
from collections import Counter, defaultdict

from PIL import Image


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATASET_DIR = os.path.join(ROOT, "Datasets")
DEFAULT_REPORT = os.path.join(ROOT, "outputs", "reports", "static_dataset_audit.md")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
LANDMARK_EXTENSIONS = {".npy", ".npz"}
DATASET_GROUP_NAMES = {
    "Dataset_MSL",
    "Dataset_MSL_Version 2",
    "AlphabetsV2",
    "NumberV2",
    "SingleWordsV2",
}


def _is_direct_class_folder(path):
    parent = os.path.basename(os.path.dirname(path))
    return parent.endswith("_MSL") or parent in DATASET_GROUP_NAMES


def audit_dataset(base_dir, report_path):
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"Dataset directory not found: {base_dir}")

    class_counts = Counter()
    formats = Counter()
    sample_types = Counter()
    sequence_lengths = defaultdict(list)
    hashes = Counter()
    broken_files = []
    empty_folders = []

    for current, dirs, files in os.walk(base_dir):
        if not dirs and not files:
            empty_folders.append(current)

        image_names = [name for name in files if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS]
        landmark_names = [name for name in files if os.path.splitext(name)[1].lower() in LANDMARK_EXTENSIONS]
        direct_class_folder = _is_direct_class_folder(current)
        class_name = os.path.basename(current) if direct_class_folder else os.path.basename(os.path.dirname(current))

        if direct_class_folder:
            class_counts[class_name] += len(image_names)
            sample_types["single_image"] += len(image_names)
        elif image_names:
            class_counts[class_name] += 1
            sample_types["frame_sequence"] += 1
            sequence_lengths[class_name].append(len(image_names))

        for name in image_names:
            path = os.path.join(current, name)
            formats[os.path.splitext(name)[1].lower()] += 1
            try:
                with Image.open(path) as image:
                    image.verify()
                with open(path, "rb") as f:
                    hashes[hashlib.sha256(f.read()).hexdigest()] += 1
            except (OSError, ValueError) as exc:
                broken_files.append((path, str(exc)))

        if landmark_names:
            landmark_class = os.path.basename(current)
            class_counts[landmark_class] += len(landmark_names)
            sample_types["landmark_file"] += len(landmark_names)
            for name in landmark_names:
                formats[os.path.splitext(name)[1].lower()] += 1

    inconsistent_classes = {
        label: sorted(set(counts))
        for label, counts in sequence_lengths.items()
        if len(set(counts)) > 1
    }
    duplicate_files = sum(count - 1 for count in hashes.values() if count > 1)
    total_samples = sum(sample_types.values())

    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    lines = [
        "# Static Dataset Audit",
        "",
        f"- Classes observed: {len(class_counts)}",
        f"- Samples observed: {total_samples}",
        f"- Sample types: {dict(sample_types)}",
        f"- File formats: {dict(formats)}",
        f"- Unreadable image files: {len(broken_files)}",
        f"- Empty folders: {len(empty_folders)}",
        f"- Exact duplicate image files: {duplicate_files}",
        f"- Classes with inconsistent frame-sequence lengths: {len(inconsistent_classes)}",
        "",
        "## Class Distribution",
        "",
    ]
    lines.extend(f"- {label}: {count}" for label, count in class_counts.most_common())
    if inconsistent_classes:
        lines.extend(["", "## Inconsistent Frame Counts", ""])
        lines.extend(f"- {label}: {counts}" for label, counts in sorted(inconsistent_classes.items()))
    if broken_files:
        lines.extend(["", "## Unreadable Files", ""])
        lines.extend(f"- `{path}`: {error}" for path, error in broken_files)
    if empty_folders:
        lines.extend(["", "## Empty Folders", ""])
        lines.extend(f"- `{path}`" for path in empty_folders)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Report saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Audit static images, frame sequences, and landmark files.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    args = parser.parse_args()
    audit_dataset(args.dataset, args.report)


if __name__ == "__main__":
    main()
