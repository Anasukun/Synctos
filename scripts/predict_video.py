import argparse
import os
import json
import torch
import numpy as np
import warnings

# Suppress PyTorch warnings for clean output
warnings.filterwarnings("ignore", category=FutureWarning)

from scripts.extract_landmarks import process_video
from stgcn_models.stgcn import STGCN
from scripts.preprocess_skeleton import normalize_skeleton

def main(video_path):
    CHECKPOINT_PATH = "outputs/checkpoints/motion_stgcn_best.pth"
    CLASS_MAP_PATH = "outputs/checkpoints/class_map.json"
    
    if not os.path.exists(video_path):
        print(json.dumps({"error": f"Video not found: {video_path}"}))
        return

    # Extract sequence using MediaPipe
    lm_seq = process_video(video_path)
    if lm_seq is None or lm_seq.shape[0] < 8:
        print(json.dumps({"error": "INSUFFICIENT_MOTION"}))
        return
        
    # Apply standard normalization
    lm_seq = normalize_skeleton(lm_seq)
        
    # Format to (1, C, T, V, M)
    lm = np.expand_dims(lm_seq, axis=-1)
    lm = np.transpose(lm, (2, 0, 1, 3))
    lm = np.expand_dims(lm, axis=0)
    
    # Pad or clip to T=64
    T = lm.shape[2]
    if T < 64:
        pad = np.zeros((1, 3, 64 - T, 50, 1))
        lm = np.concatenate((lm, pad), axis=2)
    elif T > 64:
        lm = lm[:, :, :64, :, :]
        
    tensor = torch.tensor(lm, dtype=torch.float32)
    
    # Load class map
    with open(CLASS_MAP_PATH, "r") as f:
        class_map = json.load(f)
    num_classes = len(class_map)
    idx_to_class = {int(k): v for k, v in class_map.items()}
    
    # Load model
    model = STGCN(in_channels=3, num_class=num_classes, graph_args=None, edge_importance_weighting=True)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=torch.device('cpu'), weights_only=False))
    model.eval()
    
    with torch.no_grad():
        out = model(tensor)
        probs = torch.nn.functional.softmax(out, dim=1)
        conf, pred_idx = torch.max(probs, 1)
        
        # Get Top 3
        top3_prob, top3_idx = torch.topk(probs, 3, dim=1)
        
    result = {
        "video": os.path.basename(video_path),
        "prediction": idx_to_class[pred_idx.item()],
        "confidence": float(conf.item()),
        "top3": [
            {"sign": idx_to_class[top3_idx[0][i].item()], "confidence": float(top3_prob[0][i].item())}
            for i in range(3)
        ]
    }
    
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Path to dynamic video")
    args = parser.parse_args()
    main(args.input)
