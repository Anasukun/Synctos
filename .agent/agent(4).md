# agent.md — ST-GCN Agent for Bahasa Isyarat Malaysia / Bahasa Melayu Sign Language Recognition

Mission: Build an accurate AI recognition system for Bahasa Isyarat Malaysia (BIM) / Malaysian Sign Language using MediaPipe Holistic landmark extraction and Spatial Temporal Graph Convolutional Network (ST-GCN). The system must support static signs and motion gestures, use local file-based datasets, pull available open-source datasets from Hugging Face/Kaggle when possible, and never claim high accuracy unless it passes signer-independent validation and expert review.

This markdown file is an instruction document only. It must not contain implementation code. The coding agent must create separate script files for actual implementation.

---

## 0. Non-Negotiable Instruction

Main recognition stack:

```text
MediaPipe Holistic landmarks -> normalized skeleton graph -> ST-GCN -> BIM gloss prediction
```

The main model must be ST-GCN, not Transformer.

Allowed as core model:

```text
ST-GCN
Adaptive ST-GCN
Lightweight ST-GCN
Two-stream ST-GCN using joint coordinates plus bone/velocity features
ST-GCN with temporal convolution blocks
```

Allowed for preprocessing only:

```text
MediaPipe Holistic
MediaPipe Hands
OpenCV
NumPy/Pandas preprocessing
FFmpeg video conversion
file hashing / duplicate detection
```

Not allowed as the main recognition model:

```text
Transformer
LSTM
GRU
BiLSTM
CNN-only classifier
SVM
Random Forest
KNN
MLP-only classifier
```

CNN may be used only as an optional diagnostic baseline for static images, never as the production model.

---

## 1. No YAML and No Fixed Schema Policy

Do not create YAML files.

Forbidden:

```text
*.yaml
*.yml
YAML-based experiment config
YAML-based dataset metadata
Fixed config schema examples inside this markdown
Fixed dataset index schema examples inside this markdown
```

This document must not force any exact data format. Let the coding agent decide the most practical internal format.

Keep the instruction clear: no YAML, no hard-coded schema examples in `agent.md`, and no implementation code inside `agent.md`.

---

## 2. No Embedded Code Policy

This `agent.md` file must remain a clean instruction spec.

Do not put implementation code inside this markdown file.

Forbidden inside `agent.md`:

```text
Python implementation blocks
Full class definitions
Full function definitions
Executable scripts
Long inline code snippets
```

Allowed inside `agent.md`:

```text
Plain-language requirements
Folder paths
File names
Command names without full implementation
Plain-language workflow descriptions
Pseudocode-style workflow descriptions in plain text
```

All implementation must be placed in separate script files created by the coding agent.

---

## 3. Product Goal

Create a production-minded AI pipeline that can:

1. Recognise static BIM signs from images, single frames, or short near-static clips.
2. Recognise dynamic BIM gestures from video clips or webcam streams.
3. Support fingerspelling, numbers, common BIM words, and short isolated phrases where labelled data exists.
4. Output predicted BIM gloss, optional Bahasa Melayu text, confidence score, top-k alternatives, and safe fallback states.
5. Return `UNKNOWN_SIGN` when confidence is low.
6. Return `OUT_OF_VOCABULARY` when the sign is not in the trained label set.
7. Refuse to pretend the model is accurate when signer-independent testing fails.

The system must generalise to new signers, camera devices, lighting, skin tones, hand sizes, signing speeds, backgrounds, and regional signing variation.

---

## 4. BIM Language Reality

Bahasa Isyarat Malaysia / BIM is not spoken Malay converted word-by-word into hand signs. BIM has its own signing conventions, movement, location, facial grammar, and community usage.

Rules:

```text
Do not relabel ASL as BIM.
Do not relabel BSL as BIM.
Do not relabel SIBI as BIM.
Do not use generic hand gesture datasets as BIM labels.
Use non-BIM datasets only for pretraining experiments, never as ground-truth BIM evaluation.
Keep BIM expert review as part of the build, not an optional add-on.
```

---

## 5. Dataset Strategy — File-Based First

The dataset layer must always work from local files and indexes. Online datasets may be downloaded, but training must read from local files.

### 5.1 Accepted File Inputs

Support these formats:

```text
data/raw/videos/**/*.mp4
data/raw/videos/**/*.mov
data/raw/videos/**/*.avi
data/raw/images/**/*.jpg
data/raw/images/**/*.jpeg
data/raw/images/**/*.png
data/raw/landmarks/**/*.npy
data/raw/landmarks/**/*.npz
data/raw/metadata/**/*.csv
```

### 5.2 Standard Project Folder Layout

Normalize all downloaded or uploaded datasets into this structure:

```text
bim-sign-agent/
  data/
    raw/
      huggingface/
      kaggle/
      local_uploads/
      research_datasets/
    processed/
      videos/
      images/
      frames/
      landmarks/
      graphs/
      indexes/
    splits/
      train_split
      validation_split
      test_split
      challenge_low_light_split
      challenge_fast_signing_split
      challenge_similar_signs_split
  scripts/
    pull_huggingface.py
    pull_kaggle.py
    audit_dataset.py
    build_index.py
    extract_landmarks.py
    create_splits.py
    build_graph_tensors.py
    train_static_stgcn.py
    train_motion_stgcn.py
    evaluate_classifier.py
    evaluate_calibration.py
    evaluate_unknown_rejection.py
    predict_video.py
    predict_image.py
    webcam_demo.py
  bim_graph/
    graph_definition.py
    graph_metadata
  stgcn_models/
    stgcn.py
    two_stream_stgcn.py
  outputs/
    checkpoints/
    reports/
    confusion_matrices/
    calibration/
    exported_models/
```

Important: do not create a generic source-code root folder. Use `scripts/`, `bim_graph/`, and `stgcn_models/` instead.

### 5.3 Dataset Index Requirement

Every sample must be represented in a local dataset index created by the coding agent.

The exact index format is not prescribed in this markdown file. Let the AI agent decide the most suitable local format during implementation.

The index must still capture the important training information, including sample identity, source, local file path, label, static or dynamic type, signer identity if known, split information, review status, license information, and notes about missing landmarks or poor-quality samples.

Do not include a fixed schema example in this document.


## 6. Public Dataset Pulling Rules

The agent must attempt to pull open-source Malaysian Sign Language / BIM datasets from Hugging Face, Kaggle, or trusted research repositories.

The pull scripts must:

```text
1. Download the dataset if accessible.
2. Save raw files locally.
3. Record license and dataset card metadata.
4. Detect file types.
5. Extract class names.
6. Convert samples into the local dataset index.
7. Log unavailable or restricted datasets honestly.
```

### 6.1 Hugging Face Dataset Leads

Try these first:

```text
jherng/malaysian-sign-language
PishangShedappp/malaysian-sign-language-dataset-v1
```

Expected use:

```text
jherng/malaysian-sign-language:
  BIM/MSL videos or processed tensors/features.
  Useful for motion/dynamic sign recognition where files are accessible.

PishangShedappp/malaysian-sign-language-dataset-v1:
  Processed MediaPipe skeleton/keypoint samples in NumPy format.
  Useful for ST-GCN because it is already landmark-based.
```

### 6.2 Kaggle Dataset Lead

Try this dataset if Kaggle API credentials exist:

```text
pradeepisawasan/malaysian-sign-language-msl-image-dataset
```

Expected use:

```text
Static MSL image recognition.
Use images to create pseudo-sequences and extract MediaPipe landmarks.
Do not treat image-only accuracy as proof of motion gesture accuracy.
```

### 6.3 Research Dataset Watchlist

Search for newer BIM datasets during implementation:

```text
BIM-SSD
Dynamic Malaysian Sign Language Dataset
Malaysian Sign Language recognition dataset
Bahasa Isyarat Malaysia skeleton dataset
Bahasa Isyarat Malaysia video dataset
```

If a paper describes a dataset but the files or license are not accessible, log it as:

```text
not_downloadable_yet
```

Do not pretend unavailable data was used.

---

## 7. Dataset Pull Script Requirements

### 7.1 Required Dependencies

Create `requirements.txt` containing at least:

```text
torch
torchvision
torchaudio
numpy
pandas
scikit-learn
opencv-python
mediapipe
huggingface_hub
datasets
kaggle
pyarrow
tqdm
matplotlib
onnx
onnxruntime
safetensors
```

### 7.2 Hugging Face Pull Script

Create:

```text
scripts/pull_huggingface.py
```

Responsibilities:

```text
Read dataset source IDs from the local source list chosen by the coding agent.
Attempt snapshot-style dataset download.
Attempt dataset-loader style access if available.
Save files under data/raw/huggingface/.
Record dataset metadata, license, revision, file count, and status.
Write status logs to outputs/reports/dataset_pull_huggingface_status.
Never fail the full project just because one dataset is restricted or unavailable.
```

Required dataset status values:

```text
started
downloaded
metadata_only
restricted
not_found
failed
```

### 7.3 Kaggle Pull Script

Create:

```text
scripts/pull_kaggle.py
```

Responsibilities:

```text
Read Kaggle dataset IDs from the local source list chosen by the coding agent.
Check whether Kaggle credentials exist.
Download and unzip accessible datasets.
Save files under data/raw/kaggle/.
Record dataset metadata, license if available, file count, and status.
Write status logs to outputs/reports/dataset_pull_kaggle_status.
If Kaggle credentials are missing, log the issue clearly and continue the rest of the pipeline.
```

Required dataset status values:

```text
started
downloaded
credentials_missing
restricted
not_found
failed
```

### 7.4 Dataset Source List

The coding agent must keep a local dataset source list containing Hugging Face dataset IDs, Kaggle dataset IDs, and research watchlist terms.

The exact file format is not prescribed here. The AI may choose the simplest practical format during implementation.

Do not place a fixed config structure or schema in this markdown file.


## 8. Dataset Audit Before Training

Before training, generate:

```text
outputs/reports/dataset_audit.md
```

The audit must include:

```text
Dataset source
License
Number of samples
Number of classes
Static/dynamic/continuous breakdown
File types found
Whether signer IDs exist
Whether signer-independent split is possible
Corrupted files
Missing labels
Duplicate or near-duplicate samples
Class imbalance
Risk rating
```

Allowed risk ratings:

```text
safe_for_training
prototype_only
needs_expert_review
do_not_use
```

If signer IDs are missing, the model may be trained only as:

```text
prototype_only
```

unless a reliable signer grouping method is created manually and documented.

---

## 9. Preprocessing Pipeline

### 9.1 Video and Image Processing

For each sample:

```text
1. Load image or video.
2. Convert videos to stable FPS, preferably 30 FPS.
3. Extract frames.
4. Use MediaPipe Holistic to extract landmarks.
5. Keep selected face, pose, left-hand, and right-hand landmarks.
6. Save landmark tensor as .npy.
7. Save missing-landmark mask as .npy.
8. Normalize coordinates relative to shoulders, torso, and wrist positions.
9. Compute velocity and bone features.
10. Build skeleton graph tensors for ST-GCN.
11. Save graph tensor as .npz.
12. Add sample to the local dataset index.
```

### 9.2 Landmark Node Set

Recommended node groups:

```text
Left hand: 21 nodes
Right hand: 21 nodes
Upper body pose: shoulders, elbows, wrists, nose, eyes, mouth reference, torso reference
Selected face: mouth corners, eyebrows, nose bridge, cheek reference where available
```

The exact graph must be defined in a separate graph definition file, not in YAML and not inside this markdown document.

Create:

```text
bim_graph/graph_definition.py
```

This file must define:

```text
NODE_NAMES
SELF_LINKS
INWARD_EDGES
OUTWARD_EDGES
ADJACENCY_MATRIX
```

### 9.3 Static Sign Handling

Static image signs must still pass through the ST-GCN pipeline.

For images:

```text
image -> MediaPipe landmarks -> repeat landmarks for 8 to 16 frames -> static ST-GCN classifier
```

For near-static videos:

```text
video -> select stable frames -> landmark sequence -> static ST-GCN classifier
```

Reason:

```text
A single static handshape can still benefit from graph structure because finger joints and hand-pose relationships matter.
```

### 9.4 Dynamic Gesture Handling

Dynamic signs use real temporal sequences:

```text
video -> frames -> MediaPipe Holistic landmarks -> graph sequence -> motion ST-GCN classifier
```

Recommended sequence lengths:

```text
Static signs: 8 to 16 frames
Dynamic isolated signs: 30 to 96 frames
Continuous signs: only supported if labelled continuous data exists
```

---

## 10. ST-GCN Architecture

### 10.1 Input Tensor Format

Use this tensor layout:

```text
N, C, T, V, M
```

Meaning:

```text
N = batch size
C = feature channels, usually x/y/z plus confidence/mask/velocity if included
T = frames
V = graph nodes
M = people/signers in frame, usually 1
```

### 10.2 Feature Streams

Use two-stream ST-GCN if possible:

```text
Stream 1: joint coordinates
Stream 2: bone vectors plus velocity features
```

Merge by late fusion:

```text
joint logits + bone/velocity logits -> final logits
```

If dataset is small, start with one stream:

```text
joint coordinates + mask channel
```

### 10.3 StaticSignSTGCN

Use for static signs, alphabet, numbers, and near-static handshapes.

```text
Input: N x C x T x V x M
T: 8 to 16 repeated or stable frames
Model: lightweight ST-GCN
Output: BIM gloss class
```

Let the coding agent choose static model settings based on dataset size, number of classes, landmark quality, and available hardware. Do not include a fixed settings format in this document.

### 10.4 MotionSignSTGCN

Use for isolated dynamic BIM words and short phrase gestures.

```text
Input: N x C x T x V x M
T: 30 to 96 frames
Model: deeper ST-GCN with temporal convolution
Output: BIM gloss class
```

Let the coding agent choose motion model settings based on dataset size, signing speed, sequence length variation, and available hardware. Do not include a fixed settings format in this document.

### 10.5 Continuous Signing

Do not claim continuous BIM translation unless the dataset contains continuous signing labels.

For continuous signing, use:

```text
ST-GCN encoder -> temporal logits -> CTC loss -> gloss sequence
```

Only enable this when index samples have:

```text
label_type = continuous
aligned or weakly aligned gloss sequence
sufficient signer diversity
```

---

## 11. ST-GCN Implementation File Requirements

Create:

```text
stgcn_models/stgcn.py
stgcn_models/two_stream_stgcn.py
```

These files must contain the actual implementation. Do not place implementation code inside `agent.md`.

Minimum implementation requirements:

```text
Graph convolution layer
Temporal convolution block
Residual connections
Batch normalization
Dropout
Classifier head
Optional confidence head
Support for input tensor N, C, T, V, M
Support for adjacency partitions A0, A1, A2
Support for static and motion sequence lengths
```

The model implementation must be tested with a dummy tensor before training begins.

---

## 12. Graph Construction

Create:

```text
bim_graph/graph_definition.py
```

The graph must include:

```text
self links for all nodes
finger bone links for each hand
wrist-to-pose links
shoulder-elbow-wrist pose links
selected face-expression links
left-right relation links where meaningful
```

The agent must build adjacency partitions:

```text
A0: self connections
A1: inward anatomical edges
A2: outward anatomical edges
```

Save graph metadata using a format chosen by the coding agent:

```text
data/processed/graphs/bim_graph_metadata
bim_graph/graph_metadata
```

Do not save graph config as YAML.

---

## 13. Training Requirements

### 13.1 Splitting Rules

Never use random frame split.

Split priority:

```text
1. Signer-independent split
2. Environment-independent split
3. Camera/device-independent challenge split
4. Real deployment temporal split once app data exists
```

Recommended split by signer:

```text
train: 70 percent of signers
validation: 15 percent of signers
test: 15 percent of signers
```

If signer IDs are unavailable:

```text
1. Detect duplicate files using hash.
2. Detect near-duplicates using perceptual hash or landmark similarity.
3. Group samples by folder/source/class/video origin where possible.
4. Mark evaluation as weak.
5. Do not claim production-grade accuracy.
```

### 13.2 Losses

Use:

```text
Static signs: cross entropy + label smoothing
Motion signs: cross entropy + label smoothing; optional focal loss for class imbalance
Continuous signs: CTC loss only when continuous labels exist
Confidence: temperature scaling or binary correctness prediction after training
```

### 13.3 Accuracy Gates

The model cannot be marked `production_ready` unless it passes all gates:

```text
Static top-1 accuracy, signer-independent: at least 95 percent
Static top-3 accuracy, signer-independent: at least 98 percent
Motion top-1 accuracy, signer-independent: at least 90 percent
Motion top-3 accuracy, signer-independent: at least 96 percent
Expected calibration error: 0.05 or lower
Unknown rejection precision: at least 95 percent
BIM expert review acceptance: at least 95 percent
```

If these are not achieved, label the model honestly:

```text
prototype_only
research_only
limited_vocab_only
needs_more_data
not_safe_for_real_world_use
```

---

## 14. Evaluation Report

Generate after every training run:

```text
outputs/reports/evaluation.md
```

Must include:

```text
Dataset sources used
License summary
Number of classes
Number of samples per class
Number of signers if known
Train/validation/test split method
Top-1 accuracy
Top-3 accuracy
Macro F1
Per-class F1
Confusion matrix
Similar-sign error list
Lighting/background/camera breakdown if metadata exists
Calibration curve
Unknown-sign rejection test
Expert review notes
Final status
```

Allowed final status:

```text
production_ready
prototype_only
failed_accuracy_gate
needs_more_data
needs_expert_review
```

---

## 15. Inference Rules

At inference time:

```text
If max probability is below 0.60, return UNKNOWN_SIGN.
If max probability is from 0.60 to below 0.85, return LOW_CONFIDENCE with top 3 guesses.
If motion is required but input is static, return INSUFFICIENT_MOTION.
If landmark quality is poor, return POOR_VISIBILITY.
If sign is outside trained vocabulary, return OUT_OF_VOCABULARY where detectable.
```

Return an inference result that clearly contains the status, predicted gloss, optional Bahasa Melayu translation, confidence score, top alternatives, model type, dataset version, and warnings.

The exact response format is not prescribed here. Let the AI agent choose the practical output format during implementation.


## 16. Active Learning Loop

When confidence is low:

```text
1. Ask user to re-record with better lighting.
2. Save sample only with consent.
3. Mark sample as needs_review.
4. Send sample to BIM expert reviewer.
5. Add sample to training only after validation.
6. Retrain using versioned dataset.
7. Keep old model checkpoint for rollback.
```

Never auto-label uncertain signs into the dataset without human review.

---

## 17. Repo Tasks for the Coding Agent

Create these files:

```text
requirements.txt
README.md
scripts/pull_huggingface.py
scripts/pull_kaggle.py
scripts/audit_dataset.py
scripts/build_index.py
scripts/extract_landmarks.py
scripts/create_splits.py
scripts/build_graph_tensors.py
scripts/train_static_stgcn.py
scripts/train_motion_stgcn.py
scripts/evaluate_classifier.py
scripts/evaluate_calibration.py
scripts/evaluate_unknown_rejection.py
scripts/predict_video.py
scripts/predict_image.py
scripts/webcam_demo.py
bim_graph/graph_definition.py
bim_graph/graph_metadata
stgcn_models/stgcn.py
stgcn_models/two_stream_stgcn.py
```

Do not create:

```text
*.yaml
*.yml
A generic source-code root folder
Any Transformer model file
```

---

## 18. Final Build Order

Follow this order exactly:

```text
1. Create repo structure using `scripts/`, `bim_graph/`, and `stgcn_models/`.
2. Create requirements.txt.
3. Let the coding agent choose any needed internal settings format, without using YAML and without documenting a fixed schema here.
4. Pull Hugging Face datasets.
5. Pull Kaggle dataset if Kaggle credentials exist.
6. Convert all datasets into a local file-based dataset index.
7. Audit dataset quality and license.
8. Extract or standardize MediaPipe Holistic landmarks.
9. Build BIM skeleton graph tensors.
10. Create signer-independent split if possible.
11. Train StaticSignSTGCN.
12. Train MotionSignSTGCN.
13. Calibrate confidence.
14. Evaluate challenge sets.
15. Generate reports.
16. Export best model to TorchScript and ONNX.
17. Build inference API.
18. Mark model status honestly.
```

---

## 19. Definition of Done

The project is complete only when:

```text
All accessible dataset files are pulled or logged as unavailable.
All samples are represented in a local dataset index chosen by the coding agent.
No YAML files are created.
No generic source-code root folder is created.
No implementation code is embedded inside agent.md.
Model uses MediaPipe Holistic + ST-GCN as the main architecture.
Static and dynamic signs are handled separately.
Train/test leakage checks are complete.
Unknown sign rejection works.
Evaluation report exists.
BIM expert review process is documented.
Deployment does not claim unsupported accuracy.
```

The model must be accurate, but also honest. A system that says `I am not sure` at the right time is better than a system that confidently gives the wrong sign.

---

## 20. Source Notes for Agent Maintainer

Known open dataset leads at the time this spec was updated:

```text
Hugging Face: jherng/malaysian-sign-language
Hugging Face: PishangShedappp/malaysian-sign-language-dataset-v1
Kaggle: pradeepisawasan/malaysian-sign-language-msl-image-dataset
Research watchlist: BIM-SSD / Dynamic Malaysian Sign Language Dataset
```

Known technical basis:

```text
ST-GCN is designed for skeleton-based action recognition by modeling spatial and temporal skeleton patterns.
MediaPipe Holistic is used only for landmark extraction before ST-GCN.
```

These dataset sources, licenses, and files must be rechecked during implementation because public repositories can change.
