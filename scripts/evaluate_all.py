import os
import json
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from stgcn_models.stgcn import STGCN
from scripts.dataset_utils import load_split_data

def evaluate_dataset(model, split_name, json_path, class_name_to_idx, num_classes):
    print(f"Evaluating {split_name}...")
    X, y = load_split_data(split_name, "motion", class_name_to_idx)
    if X is None:
        print(f"Failed to load {split_name}")
        return None
        
    # Count synthetic
    with open(json_path, "r") as f:
        meta = json.load(f)
    total_samples = len(meta)
    synthetic_samples = sum(1 for item in meta if item.get("is_synthetic", False))
    
    dataset = torch.utils.data.TensorDataset(torch.FloatTensor(X), torch.LongTensor(y))
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
    
    all_preds = []
    all_targets = []
    
    top1_correct = 0
    top3_correct = 0
    total = 0
    
    with torch.no_grad():
        for X_batch, y_batch in loader:
            out = model(X_batch)
            _, pred = torch.max(out, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())
            
            # Top-1 and Top-3
            _, top3_preds = torch.topk(out, 3, dim=1)
            for i in range(len(y_batch)):
                target = y_batch[i].item()
                if target == top3_preds[i][0].item():
                    top1_correct += 1
                if target in top3_preds[i].tolist():
                    top3_correct += 1
                total += 1
                
    acc_top1 = top1_correct / total
    acc_top3 = top3_correct / total
    macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))
    class_supports = cm.sum(axis=1)
    class_accs = np.zeros(num_classes)
    for i in range(num_classes):
        if class_supports[i] > 0:
            class_accs[i] = cm[i, i] / class_supports[i]
            
    idx_to_class = {v: k for k, v in class_name_to_idx.items()}
    weak_classes = [idx_to_class[i] for i in range(num_classes) if class_supports[i] > 0 and class_accs[i] == 0]
    
    per_class_results = []
    for i in range(num_classes):
        if class_supports[i] > 0:
            per_class_results.append({
                "class": idx_to_class[i],
                "support": class_supports[i],
                "accuracy": class_accs[i]
            })
            
    return {
        "split_name": split_name,
        "json_path": json_path,
        "total_samples": total_samples,
        "synthetic_samples": synthetic_samples,
        "macro_f1": macro_f1,
        "top1": acc_top1,
        "top3": acc_top3,
        "weak_classes": weak_classes,
        "per_class": per_class_results
    }

def main():
    CHECKPOINT_PATH = "outputs/checkpoints/motion_stgcn_best.pth"
    CLASS_MAP_PATH = "outputs/checkpoints/class_map.json"
    REPORTS_DIR = "outputs/reports"
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    with open(CLASS_MAP_PATH, "r") as f:
        class_map = json.load(f)
    num_classes = len(class_map)
    class_name_to_idx = {v: int(k) for k, v in class_map.items()}
    
    model = STGCN(in_channels=3, num_class=num_classes, graph_args=None, edge_importance_weighting=True)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=torch.device('cpu')))
    model.eval()
    
    datasets_to_eval = [
        ("Pristine Validation", "validation", "data/splits/validation_split.json"),
        ("Official Real Test", "test", "data/splits/test_split.json"),
        ("Augmented Training Sanity Check", "train_augmented", "data/splits/train_split_augmented.json")
    ]
    
    report_lines = ["# Comprehensive ST-GCN Evaluation Report\n"]
    report_lines.append(f"**Checkpoint Used:** `{CHECKPOINT_PATH}`\n")
    
    for title, split_name, json_path in datasets_to_eval:
        if not os.path.exists(json_path):
            print(f"Skipping {title} - {json_path} does not exist.")
            continue
            
        res = evaluate_dataset(model, split_name, json_path, class_name_to_idx, num_classes)
        if not res: continue
        
        report_lines.append(f"## {title}")
        report_lines.append(f"- **Dataset File Path:** `{res['json_path']}`")
        report_lines.append(f"- **Number of Samples:** {res['total_samples']}")
        report_lines.append(f"- **Number of Synthetic Samples:** {res['synthetic_samples']}")
        report_lines.append(f"- **Top-1 Accuracy:** {res['top1']*100:.2f}%")
        report_lines.append(f"- **Top-3 Accuracy:** {res['top3']*100:.2f}%")
        report_lines.append(f"- **Macro F1 Score:** {res['macro_f1']*100:.2f}%")
        
        if len(res['weak_classes']) == 0:
            report_lines.append(f"- **Classes with 0% Accuracy:** None (0 classes)\n")
        else:
            report_lines.append(f"- **Classes with 0% Accuracy:** {len(res['weak_classes'])} classes: {', '.join(res['weak_classes'])}\n")
            
        report_lines.append("### Per-Class Performance")
        report_lines.append("| Class | Support | Accuracy |")
        report_lines.append("|---|---|---|")
        for cls_res in sorted(res['per_class'], key=lambda x: x['accuracy']):
            report_lines.append(f"| {cls_res['class']} | {cls_res['support']} | {cls_res['accuracy']*100:.2f}% |")
        report_lines.append("\n")
        
    out_md = os.path.join(REPORTS_DIR, "comprehensive_evaluation.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"Report successfully saved to {out_md}")

if __name__ == "__main__":
    main()
