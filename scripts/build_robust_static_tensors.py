import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.static_tensor_builder import build_static_tensors


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_tensors(landmarks_dir, processed_dir, splits_dir, outputs_dir, audit_dir):
    build_static_tensors(
        landmarks_dir=landmarks_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        outputs_dir=outputs_dir,
        audit_dir=audit_dir,
        file_prefix="robust_static",
        class_map_name="robust_static_class_map.json",
        feature_config_name="robust_static_feature_config.json",
        target_frames=1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--landmarks_dir", type=str, default=os.path.join(ROOT, "data", "robust_static_landmarks"))
    parser.add_argument("--processed_dir", type=str, default=os.path.join(ROOT, "data", "robust_processed"))
    parser.add_argument("--splits_dir", type=str, default=os.path.join(ROOT, "data", "robust_splits"))
    parser.add_argument("--outputs_dir", type=str, default=os.path.join(ROOT, "outputs"))
    parser.add_argument("--audit_dir", type=str, default=os.path.join(ROOT, "outputs", "technical_artifacts"))
    args = parser.parse_args()

    build_tensors(args.landmarks_dir, args.processed_dir, args.splits_dir, args.outputs_dir, args.audit_dir)
