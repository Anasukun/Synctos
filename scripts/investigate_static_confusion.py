import os
import sys
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
import json
import torch
import numpy as np
from sklearn.metrics import confusion_matrix
from stgcn_models.stgcn import LightweightStaticSTGCN

PROCESSED_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\processed"
CKPT_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\checkpoints"
CLASS_MAP_PATH = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\static_class_map.json"
REPORT_PATH = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\reports\static_confusion_analysis.md"

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    with open(CLASS_MAP_PATH, 'r') as f:
        class_map = json.load(f)
    idx_to_class = {v: k for k, v in class_map.items()}
    num_classes = len(class_map)
    
    X_test = np.load(os.path.join(PROCESSED_DIR, "static_test_data.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "static_test_labels.npy"))
    
    # X_test is (N, 1, 50, 3). ST-GCN expects (N, 3, T, V, M). T=16, V=50.
    X_test_stgcn = np.tile(X_test, (1, 16, 1, 1))
    X_test_stgcn = np.transpose(X_test_stgcn, (0, 3, 1, 2)) # (N, 3, 16, 50)
    X_test_stgcn = np.expand_dims(X_test_stgcn, axis=-1) # (N, 3, 16, 50, 1)
    
    inputs = torch.tensor(X_test_stgcn, dtype=torch.float32).to(device)
    labels = torch.tensor(y_test, dtype=torch.long).to(device)
    
    model = LightweightStaticSTGCN(in_channels=4, num_class=num_classes, graph_args=None).to(device)
    ckpt_path = os.path.join(CKPT_DIR, "static_stgcn_best.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    
    all_preds = []
    # Batch inference to avoid OOM
    batch_size = 64
    with torch.no_grad():
        for i in range(0, len(inputs), batch_size):
            batch_inputs = inputs[i:i+batch_size]
            outputs = model(batch_inputs)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            
    cm = confusion_matrix(y_test, all_preds)
    
    with open(REPORT_PATH, 'w') as f:
        f.write("# Confusion Matrix Analysis\n\n")
        
        weak_classes = ['A', 'G', 'E', 'F', 'B', 'K', 'H', 'N', 'I']
        for cls_name in weak_classes:
            cls_idx = class_map[cls_name]
            
            f.write(f"## Analysis for Class: {cls_name}\n")
            
            # What is it actually predicting?
            actual_row = cm[cls_idx, :]
            total_actual = np.sum(actual_row)
            top_preds = np.argsort(actual_row)[::-1][:5]
            
            f.write(f"**When the true label is {cls_name} (Total: {total_actual}), the model predicts:**\n")
            for p_idx in top_preds:
                count = actual_row[p_idx]
                if count > 0:
                    f.write(f"- {idx_to_class[p_idx]}: {count} times ({(count/total_actual)*100:.1f}%)\n")
                    
            # What is falsely predicting as this class?
            pred_col = cm[:, cls_idx]
            total_pred = np.sum(pred_col)
            top_false_actuals = np.argsort(pred_col)[::-1]
            
            f.write(f"\n**When the model predicts {cls_name} (Total: {total_pred}), the true label was actually:**\n")
            for a_idx in top_false_actuals:
                count = pred_col[a_idx]
                if count > 0 and a_idx != cls_idx: # False positives
                    f.write(f"- {idx_to_class[a_idx]}: {count} times ({(count/total_pred)*100:.1f}%)\n")
            if total_pred > 0:
                true_pos = pred_col[cls_idx]
                f.write(f"- Correct ({cls_name}): {true_pos} times ({(true_pos/total_pred)*100:.1f}% precision)\n")
            f.write("\n---\n\n")
            
    print("Done generating confusion report.")

if __name__ == "__main__":
    main()
