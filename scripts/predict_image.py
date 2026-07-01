import argparse
import cv2
import torch
import json
import numpy as np
from scripts.extract_landmarks import extract_landmarks
from stgcn_models.stgcn import LightweightStaticSTGCN
from scripts.predict_utils import format_prediction

def main(image_path):
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to load image: {image_path}")
        return
        
    # Extract landmarks
    lm = extract_landmarks(img)
    # Check for poor visibility (too many zeros)
    if np.sum(lm == 0) / lm.size > 0.5:
        print(json.dumps({"status": "POOR_VISIBILITY"}))
        return
        
    # Duplicate to sequence (T=16)
    lm = np.tile(lm, (16, 1, 1))
    
    # Format to (1, C, T, V, M)
    lm = np.expand_dims(lm, axis=-1)
    lm = np.transpose(lm, (2, 0, 1, 3))
    lm = np.expand_dims(lm, axis=0)
    
    tensor = torch.tensor(lm, dtype=torch.float32)
    
    # Load model and class map (Dummy initialization for structure)
    model = LightweightStaticSTGCN(in_channels=3, num_class=10, graph_args=None)
    model.eval()
    
    # Normally load checkpoint here
    # model.load_state_dict(torch.load("outputs/checkpoints/static_stgcn_best.pth"))
    
    # Define a dummy class map for testing
    class_map = {str(i): f"SIGN_{i}" for i in range(10)}
    
    with torch.no_grad():
        out = model(tensor)
        
    result = format_prediction(out, class_map)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Path to static image")
    args = parser.parse_args()
    main(args.input)
