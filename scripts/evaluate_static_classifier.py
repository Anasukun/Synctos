import os
import json
import sys
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_static_mlp import StaticMLP
from scripts.train_static_temporal_classifier import StaticTemporalClassifier
try:
    from stgcn_models.stgcn import LightweightStaticSTGCN
except ImportError:
    LightweightStaticSTGCN = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")
METRICS_PATH = os.path.join(REPORTS_DIR, "static_evaluation_metrics.json")

def top_k_accuracy(outputs, labels, k=3):
    if outputs.ndim != 2 or len(labels) != outputs.shape[0]:
        raise ValueError("outputs and labels must contain the same number of samples")
    if outputs.shape[0] == 0:
        return 0.0
    label_tensor = torch.as_tensor(labels, device=outputs.device).reshape(-1, 1)
    top_k = outputs.topk(min(k, outputs.shape[1]), dim=1).indices
    return float((top_k == label_tensor).any(dim=1).float().mean().item())

def evaluate_model(model, data_loader, device, num_classes, model_name):
    model.eval()
    all_preds = []
    all_labels = []
    all_outputs = []
    
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            # ST-GCN compatibility
            if isinstance(outputs, tuple):
                outputs = outputs[0]
                
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_outputs.append(outputs.cpu())
            
    all_outputs = torch.cat(all_outputs, dim=0)
    top1 = accuracy_score(all_labels, all_preds)
    top2 = top_k_accuracy(all_outputs, all_labels, k=2)
    top3 = top_k_accuracy(all_outputs, all_labels, k=3)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    report_dict = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'top1': top1,
        'top2': top2,
        'top3': top3,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'report_dict': report_dict,
        'cm': cm
    }

def save_report(metrics, class_map, filepath, model_name):
    inv_map = {v: k for k, v in class_map.items()}
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w') as f:
        f.write(f"# Evaluation Report: {model_name}\n\n")
        f.write("- **Status:** internal diagnostic only; not signer-independent or external validation\n")
        f.write(f"- **Top-1 Accuracy:** {metrics['top1']:.4f}\n")
        f.write(f"- **Top-2 Accuracy:** {metrics['top2']:.4f}\n")
        f.write(f"- **Top-3 Accuracy:** {metrics['top3']:.4f}\n")
        f.write(f"- **Macro F1:** {metrics['macro_f1']:.4f}\n")
        f.write(f"- **Weighted F1:** {metrics['weighted_f1']:.4f}\n\n")
        
        f.write("## Worst Performing Classes (by F1-score)\n")
        class_metrics = []
        for i in range(len(class_map)):
            idx_str = str(i)
            if idx_str in metrics['report_dict']:
                f1 = metrics['report_dict'][idx_str]['f1-score']
                class_metrics.append((inv_map[i], f1))
            else:
                class_metrics.append((inv_map[i], 0.0))
                
        class_metrics.sort(key=lambda x: x[1])
        f.write("| Class | F1-Score |\n")
        f.write("|-------|----------|\n")
        for cls_name, f1 in class_metrics[:10]:
            f.write(f"| {cls_name} | {f1:.4f} |\n")
            
        zero_classes = [c for c, f1 in class_metrics if f1 == 0.0]
        f.write("\n## Classes with 0% Accuracy (F1 = 0)\n")
        if zero_classes:
            f.write(", ".join(zero_classes) + "\n\n")
        else:
            f.write("None\n\n")
            
        f.write("## Detailed Classification Report\n")
        f.write("| Class | Precision | Recall | F1-Score | Support |\n")
        f.write("|-------|-----------|--------|----------|---------|\n")
        for i in range(len(class_map)):
            idx_str = str(i)
            if idx_str in metrics['report_dict']:
                d = metrics['report_dict'][idx_str]
                f.write(f"| {inv_map[i]} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1-score']:.4f} | {d['support']} |\n")
                
    print(f"Report saved to {filepath}")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    test_data_path = os.path.join(PROCESSED_DIR, "static_test_data.npy")
    test_labels_path = os.path.join(PROCESSED_DIR, "static_test_labels.npy")
    
    if not os.path.exists(test_data_path):
        print("Test data not found.")
        return
        
    X_test = np.load(test_data_path)
    y_test = np.load(test_labels_path)
    
    with open(os.path.join(OUTPUTS_DIR, "static_class_map.json"), 'r') as f:
        class_map = json.load(f)
    num_classes = len(class_map)
    input_dim = int(np.prod(X_test.shape[2:])) # e.g. 150
    
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    diagnostics = {
        "status": "internal_diagnostic_only",
        "samples": int(len(y_test)),
        "signer_independent": False,
        "external_validation": False,
        "models": {},
    }

    def record_metrics(name, metrics):
        diagnostics["models"][name] = {
            key: float(metrics[key])
            for key in ("top1", "top2", "top3", "macro_f1", "weighted_f1")
        }
    
    # Evaluate MLP
    mlp_ckpt = os.path.join(CKPT_DIR, "static_mlp_best.pth")
    if os.path.exists(mlp_ckpt):
        model = StaticMLP(input_dim=input_dim, num_classes=num_classes).to(device)
        model.load_state_dict(torch.load(mlp_ckpt, map_location=device, weights_only=True))
        metrics = evaluate_model(model, test_loader, device, num_classes, "Static MLP")
        record_metrics("static_mlp", metrics)
        save_report(metrics, class_map, os.path.join(REPORTS_DIR, "static_evaluation_mlp.md"), "Static MLP")
        
    # Evaluate Temporal
    temporal_ckpt = os.path.join(CKPT_DIR, "static_temporal_best.pth")
    if os.path.exists(temporal_ckpt):
        X_test_temp = np.tile(X_test, (1, 16, 1, 1))
        loader = DataLoader(TensorDataset(torch.FloatTensor(X_test_temp), torch.LongTensor(y_test)), batch_size=64, shuffle=False)
        model = StaticTemporalClassifier(input_dim=input_dim, num_classes=num_classes).to(device)
        model.load_state_dict(torch.load(temporal_ckpt, map_location=device, weights_only=True))
        metrics = evaluate_model(model, loader, device, num_classes, "Static Temporal Classifier")
        record_metrics("static_temporal", metrics)
        save_report(metrics, class_map, os.path.join(REPORTS_DIR, "static_evaluation_temporal.md"), "Static Temporal Classifier")
        
    # Evaluate ST-GCN
    stgcn_ckpt = os.path.join(CKPT_DIR, "static_stgcn_best.pth")
    if os.path.exists(stgcn_ckpt) and LightweightStaticSTGCN is not None:
        X_test_st = np.tile(X_test, (1, 16, 1, 1))
        X_test_st = np.transpose(X_test_st, (0, 3, 1, 2))
        X_test_st = np.expand_dims(X_test_st, axis=-1)
        loader = DataLoader(TensorDataset(torch.FloatTensor(X_test_st), torch.LongTensor(y_test)), batch_size=32, shuffle=False)
        model = LightweightStaticSTGCN(in_channels=4, num_class=num_classes, graph_args=None).to(device)
        model.load_state_dict(torch.load(stgcn_ckpt, map_location=device, weights_only=True))
        metrics = evaluate_model(model, loader, device, num_classes, "Static ST-GCN")
        record_metrics("static_stgcn", metrics)
        save_report(metrics, class_map, os.path.join(REPORTS_DIR, "static_evaluation_stgcn.md"), "Static ST-GCN")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)
    print("Evaluation complete.")

if __name__ == "__main__":
    main()
