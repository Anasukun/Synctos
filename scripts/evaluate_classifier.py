import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from torch.utils.data import TensorDataset, DataLoader
from stgcn_models.stgcn import STGCN
from scripts.dataset_utils import load_split_data, load_label_map

REPORT_FILE = "outputs/reports/evaluation.md"
CHECKPOINT_DIR = "outputs/checkpoints"
CM_FILE = "outputs/reports/confusion_matrix.png"

def evaluate_classifier():
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    
    label_to_idx = load_label_map()
    if label_to_idx is None:
        print("No class_map.json found in checkpoints directory.")
        return
        
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    num_classes = len(label_to_idx)
    
    # Evaluate Motion Model
    X_test, y_test = load_split_data("test", "motion", label_to_idx)
    if X_test is None:
        print("No test motion data found.")
        return
        
    model = STGCN(in_channels=3, num_class=num_classes, graph_args=None)
    checkpoint_path = os.path.join(CHECKPOINT_DIR, "motion_stgcn_best.pth")
    if not os.path.exists(checkpoint_path):
        print(f"Model checkpoint not found at {checkpoint_path}")
        return
        
    model.load_state_dict(torch.load(checkpoint_path, map_location=torch.device('cpu')))
    model.eval()
    
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            out = model(X_batch)
            probs = torch.softmax(out, dim=1)
            _, pred = torch.max(out, 1)
            
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    
    # Metrics calculation
    top1_acc = accuracy_score(all_targets, all_preds)
    
    # Top-3 Accuracy
    top3_preds = np.argsort(all_probs, axis=1)[:, -3:]
    top3_correct = np.array([target in top3 for target, top3 in zip(all_targets, top3_preds)])
    top3_acc = top3_correct.mean()
    
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    
    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))
    
    # Per-class metrics
    class_correct = cm.diagonal()
    class_total = cm.sum(axis=1)
    class_predicted = cm.sum(axis=0)
    
    valid_classes = class_total > 0
    
    class_acc = np.zeros_like(class_total, dtype=float)
    class_precision = np.zeros_like(class_total, dtype=float)
    class_recall = np.zeros_like(class_total, dtype=float)
    class_f1 = np.zeros_like(class_total, dtype=float)
    
    class_acc[valid_classes] = class_correct[valid_classes] / class_total[valid_classes]
    
    # Precision, Recall, F1
    for i in range(num_classes):
        if class_total[i] > 0:
            p = class_correct[i] / class_predicted[i] if class_predicted[i] > 0 else 0
            r = class_correct[i] / class_total[i]
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0
            class_precision[i] = p
            class_recall[i] = r
            class_f1[i] = f
    
    # Identify missed classes (in val but not in test, etc)
    missing_classes = [idx_to_label[i] for i in range(num_classes) if class_total[i] == 0]
    
    worst_classes_idx = np.argsort(class_acc[valid_classes])[:10]
    worst_classes = [(idx_to_label[np.where(valid_classes)[0][i]], class_acc[np.where(valid_classes)[0][i]], class_total[np.where(valid_classes)[0][i]]) for i in worst_classes_idx]
    
    report = f"""# Model Evaluation Report

## Dataset & Split
- Split method: Signer-independent
- Status: Evaluation complete
- Missing classes in test data: {len(missing_classes)} classes (e.g. {", ".join(missing_classes[:5])}...)

## Metrics
- Top-1 Accuracy: {top1_acc:.4f}
- Top-3 Accuracy: {top3_acc:.4f}
- Macro F1: {macro_f1:.4f}
- Weighted F1: {weighted_f1:.4f}

## Worst-Performing Classes (Bottom 10)
| Class | Accuracy | Support (Test Samples) |
|---|---|---|
"""
    for cls_name, acc, support in worst_classes:
        report += f"| {cls_name} | {acc:.2f} | {support} |\n"
        
    report += "\n## Accuracy Gates Check\n"
    report += f"- Motion top-1 >= 90%: {'Pass' if top1_acc >= 0.9 else 'Fail'}\n"

    
    with open(REPORT_FILE, "w") as f:
        f.write(report)
        
    print(f"Generated detailed evaluation report at {REPORT_FILE}")
    
    # Plot and save confusion matrix
    plt.figure(figsize=(24, 20))
    sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=list(idx_to_label.values()), yticklabels=list(idx_to_label.values()))
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(CM_FILE, dpi=150)
    plt.close()
    print(f"Saved confusion matrix plot to {CM_FILE}")

if __name__ == "__main__":
    evaluate_classifier()

