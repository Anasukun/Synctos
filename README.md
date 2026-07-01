# Bahasa Isyarat Malaysia (BIM) AI Recognition System

An accurate AI recognition system for Bahasa Isyarat Malaysia (BIM) using MediaPipe Holistic landmark extraction and Spatial Temporal Graph Convolutional Networks (ST-GCN).

## Step-by-Step Guide to Run the Model

**1. Setup Environment:**
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

**2. Pull Datasets:**
You can pull datasets from Hugging Face or Kaggle. (If you already have Kaggle datasets downloaded, you can place them in `data/raw/kaggle/`).
```bash
python scripts/pull_huggingface.py
python scripts/pull_kaggle.py
```

**3. Build Local Index and Audit:**
```bash
python scripts/build_index.py
python scripts/audit_dataset.py
```

**4. Extract Landmarks & Build Graph Tensors:**
Run the preprocessing pipeline to extract MediaPipe landmarks and build the ST-GCN tensors.
```bash
python scripts/extract_landmarks.py
python scripts/build_graph_tensors.py
```

**5. Create Data Splits (Signer-Independent):**
```bash
python scripts/create_splits.py
```

**6. Train the Models:**
Train the Static ST-GCN (for static signs) and the Motion ST-GCN (for dynamic gestures).
```bash
python scripts/train_static_stgcn.py
python scripts/train_motion_stgcn.py
```

**7. Evaluate the Models:**
Ensure the models are accurate, well-calibrated, and properly reject unknown signs.
```bash
python scripts/evaluate_classifier.py
python scripts/evaluate_calibration.py
python scripts/evaluate_unknown_rejection.py
```

**8. Inference & Demo:**
Test the model on an image, video, or real-time webcam feed.
```bash
python scripts/predict_image.py --input path/to/image.jpg
python scripts/predict_video.py --input path/to/video.mp4
python scripts/webcam_demo.py
```

## Architecture
- **MediaPipe Holistic**: Extracts face, pose, and hand landmarks.
- **Normalized Skeleton Graph**: Converts landmarks relative to shoulders/torso.
- **ST-GCN**: Learns spatial and temporal patterns for accurate BIM recognition.
 Synctos
