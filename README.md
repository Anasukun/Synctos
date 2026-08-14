# Bahasa Isyarat Malaysia Recognition Research System

This repository contains static-sign and isolated-motion BIM/MSL recognition pipelines built from MediaPipe landmarks and ST-GCN models.

## Safety and readiness status

No model in this repository is approved for unrestricted real-world or safety-critical use.

The collection and retraining procedure is documented in [`REAL_WORLD_TRAINING.md`](REAL_WORLD_TRAINING.md).

- The robust static model is a controlled-pilot candidate only. Its high internal accuracy is not external, signer-independent evidence.
- The grouped motion model is research/demo only. Current metadata supports session/source grouping, not a defensible signer-held-out evaluation, and too many classes have fewer than three known signers.
- Accuracy is only one gate. Promotion also requires external signers, calibrated confidence, genuine out-of-vocabulary rejection, stable preprocessing, and BIM expert review.

The runtime fails closed with `UNKNOWN / UNSURE` when confidence or the Top-1/Top-2 margin is too low.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

## Data pipeline

```powershell
python scripts/pull_huggingface.py
python scripts/pull_kaggle.py
python scripts/build_index.py
python scripts/audit_dataset.py
python scripts/extract_landmarks.py
python scripts/create_splits.py --write-template
# Verify signer identities and split assignments in data\metadata\signer_manifest_template.csv,
# save the approved copy as data\metadata\signer_manifest.csv, then:
python scripts/create_splits.py
python scripts/build_graph_tensors.py
```

`build_index.py` deduplicates case-insensitive Windows extension matches. The default split command now refuses filename-derived signer IDs. Each approved signer must appear in only one split, and every retained class must be represented in train, validation, and test. The previous heuristic session split is available only through `--research-only` and can never substantiate deployment.

For newly recorded real-world data, store videos as `data/raw/realworld/<site>/<signer>/<session>/<label>/<clip>.mp4`, then run:

```powershell
python scripts/prepare_realworld_collection.py scan
# Complete the generated collection_review.csv with BIM-qualified review metadata.
python scripts/prepare_realworld_collection.py finalize
python scripts/build_index.py
python scripts/extract_landmarks.py
python scripts/create_splits.py
```

The collection scanner re-probes videos, hashes their contents, rejects exact duplicates, calculates per-class signer/session deficits, and refuses to finalize an incomplete or leaking manifest. Extracted landmark filenames are derived from the complete source path, preventing different videos with the same basename from sharing a tensor.

## Training

```powershell
python scripts/train_static_stgcn.py --research-only
python scripts/train_motion_stgcn.py
```

The current static dataset has no authoritative signer-held-out split, so static training is explicitly research-only. Static MLP checkpoints remain diagnostic/pilot baselines; the project specification requires a newly collected and validated ST-GCN for a production candidate.

The real-world motion trainer uses stronger dropout and weight decay, label smoothing, camera/scale/rotation variation, temporal speed warping, and simulated landmark/frame loss. Checkpoint selection penalizes the clean-train versus held-out-validation F1 gap. It does not mirror left and right hands because mirroring can alter linguistic meaning.

For an explicitly non-deployable experiment on the old heuristic data, use:

```powershell
python scripts/create_splits.py --research-only
python scripts/build_graph_tensors.py
python scripts/train_motion_stgcn.py --research-only
```

## Verification

```powershell
python -m unittest discover -s tests -v
python scripts/evaluate_static_classifier.py
python scripts/evaluate_classifier.py
python scripts/evaluate_calibration.py
python scripts/evaluate_unknown_rejection.py
python scripts/evaluate_generalization.py
```

The reports include Top-1, Top-2, and Top-3 accuracy. "Best-one" means Top-1 in this project.

The per-model static reports are internal diagnostics. Use `evaluate_generalization.py` for the release decision because it also checks split contamination and external-set reuse.

`evaluate_unknown_rejection.py` intentionally exits with status 2 until both known probabilities and a genuine external out-of-vocabulary probability set are available. It does not substitute random noise for real unknown signs.

## Inference

```powershell
python scripts/predict_image.py --input path\to\image.jpg
python scripts/predict_video.py --input path\to\video.mp4
python scripts/webcam_demo.py --mode static
python scripts/webcam_demo.py --mode motion
```

Default thresholds:

- Static: confidence 0.70, Top-1/Top-2 margin 0.15.
- Motion: confidence 0.70, Top-1/Top-2 margin 0.10, at least eight valid hand frames.

The default motion path uses the grouped motion checkpoint rather than the older legacy checkpoint.

## Architecture

- MediaPipe extracts hand and upper-body landmarks.
- Mask-aware normalization preserves missing landmarks as zero.
- The default static runtime uses the robust MLP only as a controlled-pilot baseline. The project specification requires a newly validated ST-GCN before production promotion.
- Grouped motion ST-GCN handles isolated dynamic signs.
- Confidence and margin gates allow the model to abstain.

Continuous BIM translation is not claimed by this repository.
