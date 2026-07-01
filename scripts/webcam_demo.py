import cv2
import torch
import json
import numpy as np
from collections import deque
from scripts.extract_landmarks import extract_landmarks
from stgcn_models.stgcn import STGCN
from scripts.predict_utils import format_prediction

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return
        
    model = STGCN(in_channels=3, num_class=10, graph_args=None)
    model.eval()
    class_map = {str(i): f"SIGN_{i}" for i in range(10)}
    
    buffer = deque(maxlen=64)
    
    print("Starting webcam demo. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        lm = extract_landmarks(frame)
        buffer.append(lm)
        
        display_text = "Buffering..."
        
        if len(buffer) == 64:
            lm_seq = np.array(buffer)
            # Format to (1, C, T, V, M)
            lm_seq = np.expand_dims(lm_seq, axis=-1)
            lm_seq = np.transpose(lm_seq, (2, 0, 1, 3))
            lm_seq = np.expand_dims(lm_seq, axis=0)
            
            tensor = torch.tensor(lm_seq, dtype=torch.float32)
            
            with torch.no_grad():
                out = model(tensor)
            
            result = format_prediction(out, class_map)
            status = result["status"]
            if status == "CONFIDENT":
                display_text = f"Pred: {result['predictions'][0]['gloss']} ({result['confidence']:.2f})"
            elif status == "LOW_CONFIDENCE":
                display_text = f"Low Conf: {result['predictions'][0]['gloss']}"
            else:
                display_text = status
                
        cv2.putText(frame, display_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("BIM Recognition", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
