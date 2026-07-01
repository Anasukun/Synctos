import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from stgcn_models.stgcn import STGCN

from scripts.dataset_utils import load_split_data

def main():
    CHECKPOINT_PATH = "outputs/checkpoints/motion_stgcn_best.pth"
    CLASS_MAP_PATH = "outputs/checkpoints/class_map.json"
    TEST_SPLIT_PATH = "data/processed/splits/test_split.json"
    REPORTS_DIR = "outputs/reports"
    
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    # Load class map
    with open(CLASS_MAP_PATH, "r") as f:
        class_map = json.load(f)
    num_classes = len(class_map)
    idx_to_class = {int(k): v for k, v in class_map.items()}
    class_name_to_idx = {v: int(k) for k, v in class_map.items()}
    
    # Load test data
    print("Loading test data...")
    X_test, y_test = load_split_data("test", "motion", class_name_to_idx)
    
    # Model configuration
    in_channels = 3 # X, Y, Z
    
    # Load model
    model = STGCN(in_channels=in_channels, num_class=num_classes, graph_args=None, edge_importance_weighting=True)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=torch.device('cpu')))
    model.eval()
    
    # Create DataLoader
    test_dataset = torch.utils.data.TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    all_preds = []
    all_targets = []
    
    print("Evaluating...")
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            out = model(X_batch)
            _, pred = torch.max(out, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())
            
    # Calculate metrics
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average='macro')
    
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test Macro F1: {macro_f1:.4f}")
    
    # Generate classification report
    target_names = [idx_to_class[i] for i in range(num_classes)]
    report_dict = classification_report(all_targets, all_preds, target_names=target_names, output_dict=True)
    report_str = classification_report(all_targets, all_preds, target_names=target_names)
    
    # Find classes with 0% accuracy (or F1 = 0)
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))
    class_accs = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    weak_classes = [target_names[i] for i, a in enumerate(class_accs) if a == 0]
    
    # Save evaluation.md
    eval_md_path = os.path.join(REPORTS_DIR, "evaluation.md")
    with open(eval_md_path, "w") as f:
        f.write("# Motion ST-GCN Evaluation Report\n\n")
        f.write(f"**Test Accuracy:** {acc:.4f}\n")
        f.write(f"**Test Macro F1:** {macro_f1:.4f}\n\n")
        f.write("## Weak Classes (0% Accuracy)\n")
        if weak_classes:
            f.write(", ".join(weak_classes) + "\n\n")
        else:
            f.write("None! All classes achieved >0% accuracy.\n\n")
        f.write("## Classification Report\n")
        f.write("```\n")
        f.write(report_str)
        f.write("\n```\n")
    print(f"Saved {eval_md_path}")
    
    # Plot Confusion Matrix
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Saved {cm_path}")

if __name__ == "__main__":
    main()
