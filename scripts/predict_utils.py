import json
import torch

def format_prediction(probs, class_map):
    probs = torch.softmax(probs, dim=1).squeeze()
    top_probs, top_indices = torch.topk(probs, 3)
    
    top_probs = top_probs.tolist()
    top_indices = top_indices.tolist()
    
    top1_prob = top_probs[0]
    
    if top1_prob < 0.60:
        return {"status": "UNKNOWN_SIGN", "confidence": top1_prob, "predictions": []}
    
    guesses = [{"gloss": class_map.get(str(idx), "UNKNOWN"), "conf": p} for idx, p in zip(top_indices, top_probs)]
    
    if 0.60 <= top1_prob < 0.85:
        return {"status": "LOW_CONFIDENCE", "confidence": top1_prob, "predictions": guesses}
        
    return {"status": "CONFIDENT", "confidence": top1_prob, "predictions": guesses[:1], "top_alternatives": guesses[1:]}
