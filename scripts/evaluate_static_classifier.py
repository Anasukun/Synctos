import os
import json
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from train_static_mlp import StaticMLP
from train_static_temporal_classifier import StaticTemporalClassifier
import sys
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
try:
    from stgcn_models.stgcn import LightweightStaticSTGCN
except ImportError:
    LightweightStaticSTGCN = None

PROCESSED_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\processed"
OUTPUTS_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs"
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")

def top_k_accuracy(outputs, labels, k=3):
    _, top_k = outputs.topk(k, dim=1)
    correct = 0
    for i in range(len(labels)):
        if labels[i] in top_k[i]:
            correct += 1
    return correct / len(labels)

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
    top3 = top_k_accuracy(all_outputs, all_labels, k=3)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    report_dict = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'top1': top1,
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
        f.write(f"- **Top-1 Accuracy:** {metrics['top1']:.4f}\n")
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
    
    # Evaluate MLP
    mlp_ckpt = os.path.join(CKPT_DIR, "static_mlp_best.pth")
    if os.path.exists(mlp_ckpt):
        model = StaticMLP(input_dim=input_dim, num_classes=num_classes).to(device)
        model.load_state_dict(torch.load(mlp_ckpt, map_location=device))
        metrics = evaluate_model(model, test_loader, device, num_classes, "Static MLP")
        save_report(metrics, class_map, os.path.join(REPORTS_DIR, "static_evaluation_mlp.md"), "Static MLP")
        
    # Evaluate Temporal
    temporal_ckpt = os.path.join(CKPT_DIR, "static_temporal_best.pth")
    if os.path.exists(temporal_ckpt):
        X_test_temp = np.tile(X_test, (1, 16, 1, 1))
        loader = DataLoader(TensorDataset(torch.FloatTensor(X_test_temp), torch.LongTensor(y_test)), batch_size=64, shuffle=False)
        model = StaticTemporalClassifier(input_dim=input_dim, num_classes=num_classes).to(device)
        model.load_state_dict(torch.load(temporal_ckpt, map_location=device))
        metrics = evaluate_model(model, loader, device, num_classes, "Static Temporal Classifier")
        save_report(metrics, class_map, os.path.join(REPORTS_DIR, "static_evaluation_temporal.md"), "Static Temporal Classifier")
        
    # Evaluate ST-GCN
    stgcn_ckpt = os.path.join(CKPT_DIR, "static_stgcn_best.pth")
    if os.path.exists(stgcn_ckpt) and LightweightStaticSTGCN is not None:
        X_test_st = np.tile(X_test, (1, 16, 1, 1))
        X_test_st = np.transpose(X_test_st, (0, 3, 1, 2))
        X_test_st = np.expand_dims(X_test_st, axis=-1)
        loader = DataLoader(TensorDataset(torch.FloatTensor(X_test_st), torch.LongTensor(y_test)), batch_size=32, shuffle=False)
        model = LightweightStaticSTGCN(in_channels=4, num_class=num_classes, graph_args=None).to(device)
        model.load_state_dict(torch.load(stgcn_ckpt, map_location=device))
        metrics = evaluate_model(model, loader, device, num_classes, "Static ST-GCN")
        save_report(metrics, class_map, os.path.join(REPORTS_DIR, "static_evaluation_stgcn.md"), "Static ST-GCN")
        
    print("Evaluation complete.")

if __name__ == "__main__":
    main()
