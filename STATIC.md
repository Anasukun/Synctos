# Static Signs Model Implementation Plan

> Historical implementation plan. Current audited readiness is documented in `README.md` and `MODEL_GENERALIZATION_SUMMARY.md`; those reports override earlier prototype assumptions below.

## Project Context

The motion ST-GCN was originally treated as a frozen prototype baseline. The final audit found that its split is not signer-independent and its train-to-test gap is too large, so it is research/demo only and must be retrained on authoritative held-out signers.

The next stage is to build a separate Static Signs model pipeline.

Important dataset note:

The static dataset is mixed-format:

1. Some samples are true single-image static signs.
2. Some samples are frame-sequence samples, meaning they are not MP4 videos but folders of ordered images, like a flipbook.

Therefore, the static pipeline must support both:

- single image input
- ordered frame sequence input

Do not assume all static signs are one image only.  
Do not assume all frame sequences are motion signs.  
Do not assume ST-GCN is automatically the best architecture for static signs.

---

## Main Goal

Build a reliable Static Signs recognition pipeline with:

- dataset audit
- landmark extraction
- static preprocessing
- clean static tensors
- separate static label mapping
- model comparison
- proper evaluation
- separate inference first
- combined inference later

---

# 1. Audit Static Dataset First

Before training anything, scan and summarize the static dataset.

Create:

```text
scripts/audit_static_dataset.py
```

The audit script must report:

```text
- total number of static classes
- total number of samples
- samples per class
- file format per sample
- whether each sample is:
  - single image
  - frame sequence folder
  - already extracted landmark file
- broken or missing files
- empty frame folders
- unreadable images
- inconsistent frame counts
- duplicate or suspicious files
- class imbalance
```

For frame-sequence folders, use natural filename sorting.

Correct order:

```text
frame_1.png
frame_2.png
frame_10.png
```

Incorrect order:

```text
frame_1.png
frame_10.png
frame_2.png
```

Save the audit report to:

```text
outputs/reports/static_dataset_audit.md
```

Do not start training until this audit is clean enough.

---

# 2. Separate Static Data Types

Classify static samples into two subtypes:

```text
A. Single-image static samples
B. Frame-sequence static samples
```

Single-image samples should be treated as one static pose.

Frame-sequence samples should be treated as ordered frames.

Do not randomly shuffle frames inside a sample.

For frame-sequence samples:

1. Load frames in correct order.
2. Extract landmarks from each frame.
3. Compute a simple motion score.
4. Decide whether the sample is mostly static or contains useful temporal information.

If motion is very low:

```text
Treat as static pose sequence.
```

If motion is meaningful:

```text
Preserve temporal sequence.
```

---

# 3. Landmark Extraction

If the static data is still images or frame folders, extract landmarks first.

Create or update:

```text
scripts/extract_static_landmarks.py
```

The script must support:

```text
- single image input
- folder of ordered image frames
- batch processing by class
- saving landmarks as .npy
- saving metadata as .json
```

Save extracted landmarks to:

```text
data/static_landmarks/
```

Do not mix static landmarks with motion landmarks.

Each extracted sample should store metadata like:

```json
{
  "sample_id": "...",
  "label": "...",
  "source_type": "single_image_or_frame_sequence",
  "source_path": "...",
  "num_frames": 1,
  "landmark_format": "...",
  "has_missing_keypoints": true,
  "missing_keypoint_ratio": 0.0
}
```

---

# 4. Static Preprocessing Rules

Create a shared preprocessing module:

```text
scripts/static_preprocessing.py
```

This module must be used consistently by:

```text
- extract_static_landmarks.py
- build_static_tensors.py
- train_static_mlp.py
- train_static_temporal_classifier.py
- train_static_stgcn.py
- evaluate_static_classifier.py
- static inference scripts
```

Preprocessing must include:

```text
- consistent landmark order
- missing-keypoint masking
- coordinate normalization
- scale normalization
- optional hand/body centering
- safe handling of confidence scores if available
- no fake keypoints created from missing coordinates
```

If `(0, 0)` or `(0, 0, 0)` means missing keypoints, mask them properly.

Do not rotate, scale, jitter, or normalize missing points as real coordinates.

---

# 5. Build Static Tensor Files

Create:

```text
scripts/build_static_tensors.py
```

This script should produce:

```text
data/processed/static_train_data.npy
data/processed/static_train_labels.npy

data/processed/static_validation_data.npy
data/processed/static_validation_labels.npy

data/processed/static_test_data.npy
data/processed/static_test_labels.npy
```

Static model must have its own class map:

```text
outputs/static_class_map.json
```

Do not reuse:

```text
outputs/class_map.json
```

because that belongs to the Motion model.

Also generate:

```text
outputs/reports/static_class_distribution.md
```

---

# 6. Static Train / Validation / Test Split

Create clean static split files:

```text
data/splits/static_train_split.json
data/splits/static_validation_split.json
data/splits/static_test_split.json
```

Use stratified splitting by class.

If signer/person ID exists, use signer-independent splitting.

If signer/person ID does not exist, mention this limitation clearly in the report.

Validation and test sets must remain real and untouched.

Do not use synthetic validation or synthetic test data as official evaluation.

---

# 7. Model Comparison Strategy

Do not train only Static ST-GCN.

Compare at least three models:

```text
1. MLP on flattened normalized keypoints
2. Small temporal/keypoint classifier for frame-sequence samples
3. Static ST-GCN
```

Recommended files:

```text
scripts/train_static_mlp.py
scripts/train_static_temporal_classifier.py
scripts/train_static_stgcn.py
```

The MLP baseline is important because static signs may not need heavy graph-temporal learning.

If the MLP beats ST-GCN, do not force ST-GCN.

For single-image samples:

```text
Use T = 1 or flattened keypoints.
```

For frame-sequence samples:

```text
Use ordered frames and convert to a fixed temporal length, for example T = 16.
```

For Static ST-GCN:

```text
If the model requires temporal input, single-image samples can be repeated across T frames.
```

But this should be treated as an experiment, not assumed to be the best approach.

---

# 8. Static Augmentation

Use safe augmentation only.

For landmark/keypoint data:

```text
- small coordinate jitter
- small scaling
- small translation
- small rotation
```

For image data before landmark extraction:

```text
- mild brightness change
- mild contrast change
- slight crop/resize
```

Avoid aggressive horizontal flipping unless it is confirmed that flipping does not change the sign meaning.

Do not use synthetic data to pollute validation or test splits.

---

# 9. Training Rules

Each static model must use:

```text
- shared static label mapping
- weighted loss if class imbalance exists
- capped class weights
- Macro F1 checkpointing
- resumable checkpointing
- fixed random seed
- proper logging
```

The best checkpoint should be selected by:

```text
Validation Macro F1
```

not only accuracy.

Save checkpoints separately:

```text
outputs/checkpoints/static_mlp_best.pth
outputs/checkpoints/static_temporal_best.pth
outputs/checkpoints/static_stgcn_best.pth
```

---

# 10. Evaluation Rules

Create:

```text
scripts/evaluate_static_classifier.py
```

The evaluation must include:

```text
- Top-1 Accuracy
- Top-3 Accuracy
- Macro F1
- Weighted F1
- per-class precision
- per-class recall
- per-class F1
- per-class support
- confusion matrix
- worst-performing classes
- classes with 0% accuracy
- missing classes in validation/test
```

Reports should be saved to:

```text
outputs/reports/static_evaluation_mlp.md
outputs/reports/static_evaluation_temporal.md
outputs/reports/static_evaluation_stgcn.md
outputs/reports/static_model_comparison.md
```

The final selected static model should be chosen based on:

```text
- validation Macro F1
- official test performance
- stability across classes
- simplicity of deployment
- real-world inference behavior
```

---

# 11. Visual QA

Before full training, generate visual QA previews.

Create:

```text
scripts/preview_static_landmarks.py
```

For single-image samples, show:

```text
Original image + extracted skeleton overlay
```

For frame-sequence samples, show:

```text
Frame strip preview with skeleton overlay
```

Preview at least:

```text
5 to 10 random samples per class, or enough to catch broken landmark extraction.
```

Check:

```text
- are hands detected correctly?
- are fingers visible?
- are body/hand landmarks connected correctly?
- are missing keypoints masked?
- are frame sequences ordered correctly?
- does the frame sequence still represent the intended static sign?
```

Do not train until visual QA is acceptable.

---

# 12. Smoke Test Before Full Training

Before full training, run a tiny smoke test.

Smoke test should verify:

```text
- dataset loads correctly
- tensor shapes are correct
- labels align with static_class_map.json
- loss is finite
- no NaN
- validation metrics generate correctly
- checkpoint saves correctly
```

Run only:

```text
1 to 3 epochs
```

Do not run full training until the smoke test passes.

---

# 13. Static and Motion Inference Strategy

Build static and motion inference as separate pipelines first.

Do not create a fully automatic combined inference system yet.

For the prototype, use manual mode selection:

```text
Static Mode
Motion Mode
```

Each mode must use its own:

```text
- preprocessing
- checkpoint
- tensor format
- class map
```

Motion inference should use:

```text
- motion checkpoint
- motion class map
- motion preprocessing
- motion tensor format
- video or ordered frame sequence input
```

Static inference should use:

```text
- static checkpoint
- static class map
- static preprocessing
- static tensor format
- single image or ordered frame sequence input
```

Recommended inference scripts:

```text
scripts/predict_motion_from_video.py
scripts/predict_motion_from_frames.py
scripts/predict_image.py
scripts/predict_static_from_frames.py
```

After both static and motion pipelines are stable, create:

```text
scripts/predict_sign.py
```

The first version of `predict_sign.py` should still use manual routing:

```text
User selects Static or Motion mode
↓
Correct preprocessing pipeline is used
↓
Correct model is loaded
↓
Top-1 and Top-3 predictions are returned
```

Automatic static-vs-motion detection should be treated as a future improvement.

This prevents debugging confusion between:

```text
- static model errors
- motion model errors
- preprocessing errors
- routing errors
- class-map mismatches
- tensor shape mismatches
```

---

# 14. Static Inference Scripts

After the best static model is selected, create:

```text
scripts/predict_image.py
scripts/predict_static_from_frames.py
```

The inference scripts must output:

```text
- Top-1 prediction
- Top-3 predictions
- confidence scores
- processed tensor shape
- class map used
```

For real-world prototype use, add confidence thresholding.

Example rule:

```text
If confidence < 0.70, output "uncertain / try again".
```

---

# 15. Do Not Combine Static + Motion Yet

For now:

```text
Motion model = frozen
Static model = separate pipeline
```

Do not build the final automatic combined app/router until the static model is trained and evaluated.

Later, the combined system can be:

```text
Input
↓
User-selected mode or static/motion detector
↓
Static model OR Motion model
↓
Top-1 + Top-3 prediction
↓
Final output
```

Manual mode selection should come first.

Automatic mode detection can come later.

---

# 16. Required Final Static Report

At the end, generate:

```text
outputs/reports/static_final_walkthrough.md
```

The report must include:

```text
- dataset summary
- data format explanation
- how single images were handled
- how frame-sequence samples were handled
- preprocessing method
- models compared
- validation metrics
- test metrics
- confusion matrix
- worst classes
- selected model
- reason for choosing that model
- limitations
- future improvements
```

Do not overclaim real-world perfection.

Use wording such as:

```text
The static model is suitable for prototype-level demonstration.
```

Do not say:

```text
The static model is 100% accurate in real-world use.
```

---

# 17. Final Instruction to AI Agent

Proceed with the Static Signs model pipeline carefully.

Follow this order:

```text
1. Audit the static dataset.
2. Identify single-image vs frame-sequence samples.
3. Extract landmarks.
4. Build static tensors.
5. Create static label mapping.
6. Generate visual QA previews.
7. Train simple MLP baseline.
8. Train small temporal/keypoint classifier.
9. Train Static ST-GCN as comparison.
10. Evaluate all models honestly.
11. Select the best static model.
12. Build separate static inference.
13. Keep static and motion inference separate first.
14. Create manual combined inference later.
```

Do not shortcut:

```text
- dataset audit
- frame ordering
- missing-keypoint masking
- label mapping
- visual QA
- smoke testing
- real evaluation
```

The goal is a strong prototype, not fake perfection.
