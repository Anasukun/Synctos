import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.static_tensor_builder import build_static_tensors


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANDMARKS_DIR = os.path.join(ROOT, "data", "static_landmarks")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
SPLITS_DIR = os.path.join(ROOT, "data", "splits")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
AUDIT_DIR = os.path.join(OUTPUTS_DIR, "technical_artifacts")


def build_tensors():
    build_static_tensors(
        landmarks_dir=LANDMARKS_DIR,
        processed_dir=PROCESSED_DIR,
        splits_dir=SPLITS_DIR,
        outputs_dir=OUTPUTS_DIR,
        audit_dir=AUDIT_DIR,
        file_prefix="static",
        class_map_name="static_class_map.json",
        feature_config_name="static_feature_config.json",
        target_frames=1,
    )


if __name__ == "__main__":
    build_tensors()
