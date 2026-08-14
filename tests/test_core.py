import unittest
import csv
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_calibration import compute_ece
from scripts.evaluate_static_classifier import top_k_accuracy
from scripts.evaluate_unknown_rejection import collect_unknown_probabilities, compute_rejection_metrics
from scripts.build_index import get_files_by_ext, parse_collection_path
from scripts.create_splits import _validate_authoritative_rows
from scripts.landmark_paths import canonical_landmark_path
from scripts.prepare_realworld_collection import (
    REVIEW_FIELDS,
    build_coverage_report,
    discover_recordings,
    finalize_manifest,
    write_review_csv,
)
from scripts.predict_video import load_motion_model
from scripts.preprocess_skeleton import normalize_skeleton
from scripts.train_motion_stgcn_grouped_v2 import (
    augment_motion_tensor,
    validate_split_contract,
    validate_tensor_class_coverage,
)
from scripts.train_static_stgcn import train_stgcn
from stgcn_models.stgcn import TinyMotionSTGCN


class MetricTests(unittest.TestCase):
    def test_top_k_accuracy_uses_ranked_classes(self):
        logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]] * 4)
        labels = np.array([0, 1, 2, 3])
        self.assertAlmostEqual(top_k_accuracy(logits, labels, 1), 0.25)
        self.assertAlmostEqual(top_k_accuracy(logits, labels, 2), 0.50)
        self.assertAlmostEqual(top_k_accuracy(logits, labels, 3), 0.75)

    def test_ece_is_zero_for_perfect_confidence(self):
        probabilities = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.assertAlmostEqual(compute_ece(probabilities, np.array([0, 1])), 0.0)

    def test_unknown_rejection_counts_known_false_rejections(self):
        known = np.array([[0.90, 0.10], [0.55, 0.45]])
        unknown = np.array([[0.40, 0.30, 0.30], [0.80, 0.10, 0.10]])
        metrics = compute_rejection_metrics(known, unknown, 0.60, 0.10)
        self.assertEqual(metrics["known_false_rejections"], 1)
        self.assertEqual(metrics["unknown_correct_rejections"], 1)
        self.assertAlmostEqual(metrics["rejection_precision"], 0.5)


class PipelineTests(unittest.TestCase):
    @staticmethod
    def _passing_video_probe(_):
        return {
            "frames": 30,
            "fps": 30.0,
            "duration_seconds": 1.0,
            "width": 640,
            "height": 480,
            "quality_status": "pass",
            "quality_issues": "",
        }

    def test_authoritative_manifest_creates_disjoint_signer_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            processed = []
            rows = []
            for signer, split in (("person-a", "train"), ("person-b", "validation"), ("person-c", "test")):
                path = Path(directory, f"{signer}.mp4")
                path.touch()
                processed.append({"filepath": str(path), "label": "hello", "source": "test"})
                rows.append(
                    {
                        "filepath": str(path),
                        "label": "hello",
                        "signer_id": signer,
                        "session_id": "one",
                        "split": split,
                        "review_status": "approved",
                    }
                )
            splits = _validate_authoritative_rows(rows, processed)
        self.assertEqual({row["signer_id"] for row in splits["train"]}, {"person-a"})
        self.assertEqual({row["signer_id"] for row in splits["validation"]}, {"person-b"})
        self.assertEqual({row["signer_id"] for row in splits["test"]}, {"person-c"})

    def test_authoritative_manifest_rejects_signer_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            processed = []
            rows = []
            for index, split in enumerate(("train", "validation", "test")):
                path = Path(directory, f"sample-{index}.mp4")
                path.touch()
                processed.append({"filepath": str(path), "label": "hello", "source": "test"})
                rows.append(
                    {
                        "filepath": str(path),
                        "label": "hello",
                        "signer_id": "same-person" if index < 2 else "person-c",
                        "session_id": str(index),
                        "split": split,
                        "review_status": "approved",
                    }
                )
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                _validate_authoritative_rows(rows, processed)

    def test_realworld_training_rejects_research_split_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "audit.json")
            path.write_text(
                '{"signer_independent": false, "signer_id_source": "filename_heuristic", '
                '"signer_group_overlap_count": 5}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "Refusing real-world training"):
                validate_split_contract(research_only=False, audit_path=str(path))
            audit = validate_split_contract(research_only=True, audit_path=str(path))
        self.assertFalse(audit["signer_independent"])

    def test_static_training_requires_explicit_research_mode(self):
        with self.assertRaisesRegex(RuntimeError, "Refusing real-world static training"):
            train_stgcn(research_only=False, epochs=1)

    def test_unknown_collection_requires_real_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "No unknown/OOV videos"):
                collect_unknown_probabilities(directory, "unused", str(Path(directory, "probs.npy")))

    def test_motion_augmentation_preserves_permanently_missing_nodes(self):
        torch.manual_seed(3)
        tensor = torch.zeros(3, 16, 50, 1)
        tensor[:, :, 0, 0] = torch.tensor([0.5, 0.25, 0.1]).view(3, 1)
        augmented = augment_motion_tensor(tensor.clone())
        self.assertEqual(tuple(augmented.shape), tuple(tensor.shape))
        self.assertTrue(torch.all(torch.isfinite(augmented)))
        self.assertTrue(torch.equal(augmented[:, :, 1, :], torch.zeros_like(augmented[:, :, 1, :])))

    def test_postprocessing_class_coverage_is_required(self):
        metadata = {
            "train": [{"label": "hello"}, {"label": "thanks"}],
            "validation": [{"label": "hello"}],
            "test": [{"label": "hello"}, {"label": "thanks"}],
        }
        with self.assertRaisesRegex(ValueError, "missing 1 training labels"):
            validate_tensor_class_coverage(metadata)

    def test_windows_extension_scan_deduplicates_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "first.mp4").touch()
            Path(directory, "second.MP4").touch()
            files = get_files_by_ext(directory, ["mp4"])
        self.assertEqual(len(files), 2)
        self.assertEqual(len({os.path.normcase(os.path.abspath(path)) for path in files}), 2)

    def test_landmark_paths_do_not_collide_for_equal_basenames(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory, "one", "clip.mp4")
            second = Path(directory, "two", "clip.mp4")
            self.assertNotEqual(
                canonical_landmark_path(str(first), directory),
                canonical_landmark_path(str(second), directory),
            )

    def test_collection_path_uses_explicit_signer_and_session(self):
        path = os.path.join(
            "data", "raw", "realworld", "site-a", "signer-01", "session-02", "hello", "clip.mp4"
        )
        metadata = parse_collection_path(path)
        self.assertEqual(metadata["site_id"], "site-a")
        self.assertEqual(metadata["signer_id"], "signer-01")
        self.assertEqual(metadata["session_id"], "session-02")
        self.assertEqual(metadata["label"], "hello")

    def test_collection_duplicate_content_fails_quality(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "realworld")
            for signer in ("signer-a", "signer-b"):
                path = root / "site-a" / signer / "session-1" / "hello" / "clip.mp4"
                path.parent.mkdir(parents=True)
                path.write_bytes(b"same-video")
            rows, errors = discover_recordings(str(root), probe_fn=self._passing_video_probe)
        self.assertFalse(errors)
        self.assertEqual({row["quality_status"] for row in rows}, {"fail"})
        self.assertTrue(all("duplicate_content" in row["quality_issues"] for row in rows))

    def test_collection_finalization_builds_ready_manifest(self):
        assignments = {
            **{f"train-{index}": "train" for index in range(5)},
            **{f"validation-{index}": "validation" for index in range(2)},
            **{f"test-{index}": "test" for index in range(2)},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "realworld")
            for signer, split in assignments.items():
                for session in ("session-1", "session-2"):
                    path = root / "site-a" / signer / session / "hello" / "clip.mp4"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(f"{signer}-{session}-{split}".encode())
            rows, errors = discover_recordings(str(root), probe_fn=self._passing_video_probe)
            self.assertFalse(errors)
            review_path = Path(directory, "review.csv")
            write_review_csv(rows, str(review_path))
            for row in rows:
                row["split"] = assignments[row["signer_id"]]
                row["review_status"] = "approved"
                row["reviewer_id"] = "bim-reviewer-01"
                row["reviewed_at_utc"] = "2026-08-14T00:00:00Z"
            with review_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            manifest_path = Path(directory, "manifest.csv")
            report_path = Path(directory, "report.json")
            _, report = finalize_manifest(
                collection_root=str(root),
                review_csv=str(review_path),
                manifest_path=str(manifest_path),
                report_path=str(report_path),
                probe_fn=self._passing_video_probe,
            )
            with manifest_path.open(encoding="utf-8") as stream:
                manifest_rows = list(csv.DictReader(stream))
        self.assertTrue(report["ready_for_authoritative_split"])
        self.assertEqual(report["approved_recordings"], 18)
        self.assertEqual(len(manifest_rows), 18)

    def test_collection_coverage_rejects_underrepresented_class(self):
        rows = [
            {
                "label": "hello",
                "signer_id": "only-one",
                "session_id": "session-1",
                "site_id": "site-a",
                "split": "train",
                "review_status": "approved",
                "quality_status": "pass",
            }
        ]
        report = build_coverage_report(rows)
        self.assertFalse(report["ready_for_authoritative_split"])
        self.assertTrue(report["coverage_deficits"])
        self.assertTrue(report["session_deficits"])

    def test_normalization_preserves_missing_landmarks(self):
        landmarks = np.zeros((1, 50, 3), dtype=np.float32)
        landmarks[0, 0] = [2.0, 2.0, 0.0]
        landmarks[0, 45] = [0.0, 1.0, 0.0]
        landmarks[0, 46] = [2.0, 1.0, 0.0]
        normalized = normalize_skeleton(landmarks)
        np.testing.assert_array_equal(normalized[0, 1], np.zeros(3, dtype=np.float32))
        self.assertTrue(np.all(np.isfinite(normalized)))

    def test_tiny_motion_model_output_shape(self):
        model = TinyMotionSTGCN(in_channels=3, num_class=7, graph_args=None)
        model.eval()
        with torch.no_grad():
            output = model(torch.zeros(2, 3, 16, 50, 1))
        self.assertEqual(tuple(output.shape), (2, 7))

    def test_release_motion_artifact_loads(self):
        model, labels, temporal_length, feature_mode, _ = load_motion_model()
        self.assertEqual(len(labels), 90)
        self.assertEqual(temporal_length, 32)
        self.assertEqual(feature_mode, "coords")
        self.assertGreater(sum(parameter.numel() for parameter in model.parameters()), 0)


if __name__ == "__main__":
    unittest.main()
