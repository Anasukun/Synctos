import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stgcn_models.static_mlp import StaticMLP


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "robust_processed")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints", "static_mlp_robusthands_v2")
ARTIFACT_DIR = os.path.join(OUTPUTS_DIR, "technical_artifacts")


def _evaluate(model, loader, criterion, device):
    model.eval()
    losses = []
    preds = []
    targets = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            losses.append(float(loss.item()))
            pred = torch.argmax(outputs, dim=1)
            preds.extend(pred.cpu().numpy())
            targets.extend(labels.cpu().numpy())
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": accuracy_score(targets, preds) if targets else 0.0,
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0) if targets else 0.0,
    }


def train_mlp(epochs=50, patience=8, resume=False):
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    train_data_path = os.path.join(PROCESSED_DIR, "robust_static_train_data.npy")
    train_labels_path = os.path.join(PROCESSED_DIR, "robust_static_train_labels.npy")
    val_data_path = os.path.join(PROCESSED_DIR, "robust_static_validation_data.npy")
    val_labels_path = os.path.join(PROCESSED_DIR, "robust_static_validation_labels.npy")
    if not os.path.exists(train_data_path):
        print("Data not found. Please run build_robust_static_tensors.py first.")
        return

    X_train = np.load(train_data_path)
    y_train = np.load(train_labels_path)
    X_val = np.load(val_data_path)
    y_val = np.load(val_labels_path)

    with open(os.path.join(OUTPUTS_DIR, "robust_static_class_map.json"), "r", encoding="utf-8") as f:
        class_map = json.load(f)
    num_classes = len(class_map)
    input_dim = int(np.prod(X_train.shape[1:]))

    with open(os.path.join(CKPT_DIR, "static_class_map.json"), "w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2)

    feature_config_path = os.path.join(OUTPUTS_DIR, "checkpoints", "robust_static_feature_config.json")
    if os.path.exists(feature_config_path):
        with open(feature_config_path, "r", encoding="utf-8") as f:
            feature_config = json.load(f)
        with open(os.path.join(CKPT_DIR, "robust_static_feature_config.json"), "w", encoding="utf-8") as f:
            json.dump(feature_config, f, indent=2)

    class_counts = np.bincount(y_train, minlength=num_classes)
    weights = len(y_train) / (num_classes * np.maximum(class_counts, 1))
    weights = np.clip(weights, 0.25, 8.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    train_eval_loader = DataLoader(train_dataset, batch_size=128, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    model = StaticMLP(input_dim=input_dim, num_classes=num_classes, dropout=0.35).to(device)
    criterion = nn.CrossEntropyLoss(weight=tensor_weights, label_smoothing=0.03)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    latest_ckpt_path = os.path.join(CKPT_DIR, "static_mlp_latest.pth")
    best_ckpt_path = os.path.join(CKPT_DIR, "static_mlp_best.pth")
    best_f1 = 0.0
    start_epoch = 0
    epochs_without_improvement = 0

    if resume and os.path.exists(latest_ckpt_path):
        checkpoint = torch.load(latest_ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint.get("best_f1", 0.0)
        print(f"Resumed from {latest_ckpt_path} at epoch {start_epoch}.")

    log_path = os.path.join(ARTIFACT_DIR, "static_training_log.csv")
    with open(log_path, "a" if resume else "w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(
            log_file,
            fieldnames=[
                "epoch",
                "learning_rate",
                "train_loss",
                "train_accuracy",
                "train_macro_f1",
                "validation_loss",
                "validation_accuracy",
                "validation_macro_f1",
            ],
        )
        if not resume or os.path.getsize(log_path) == 0:
            writer.writeheader()

        for epoch in range(start_epoch, start_epoch + epochs):
            model.train()
            for inputs, labels in train_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            train_metrics = _evaluate(model, train_eval_loader, criterion, device)
            val_metrics = _evaluate(model, val_loader, criterion, device)
            scheduler.step(val_metrics["macro_f1"])
            current_lr = optimizer.param_groups[0]["lr"]

            writer.writerow(
                {
                    "epoch": epoch + 1,
                    "learning_rate": current_lr,
                    "train_loss": train_metrics["loss"],
                    "train_accuracy": train_metrics["accuracy"],
                    "train_macro_f1": train_metrics["macro_f1"],
                    "validation_loss": val_metrics["loss"],
                    "validation_accuracy": val_metrics["accuracy"],
                    "validation_macro_f1": val_metrics["macro_f1"],
                }
            )
            log_file.flush()

            if val_metrics["macro_f1"] > best_f1:
                best_f1 = val_metrics["macro_f1"]
                epochs_without_improvement = 0
                torch.save(model.state_dict(), best_ckpt_path)
            else:
                epochs_without_improvement += 1

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_f1": best_f1,
                    "input_dim": input_dim,
                    "num_classes": num_classes,
                    "class_weights": weights.tolist(),
                },
                latest_ckpt_path,
            )

            print(
                f"Epoch {epoch + 1} - LR {current_lr:.6f} - "
                f"Train Loss {train_metrics['loss']:.4f} Acc {train_metrics['accuracy']:.4f} F1 {train_metrics['macro_f1']:.4f} - "
                f"Val Loss {val_metrics['loss']:.4f} Acc {val_metrics['accuracy']:.4f} F1 {val_metrics['macro_f1']:.4f}"
            )

            if epochs_without_improvement >= patience:
                print(f"Early stopping after {patience} epochs without validation Macro F1 improvement.")
                break

    print(f"Training complete. Best Validation Macro F1: {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_mlp(epochs=args.epochs, patience=args.patience, resume=args.resume)
