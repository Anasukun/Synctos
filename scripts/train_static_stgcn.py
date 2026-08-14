import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score
import json
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
try:
    from stgcn_models.stgcn import LightweightStaticSTGCN
except ImportError:
    print("Warning: stgcn_models not found. Please ensure it exists for this script.")
    LightweightStaticSTGCN = None

PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_stgcn(research_only=False, epochs=50, patience=8):
    if not research_only:
        raise RuntimeError(
            "Refusing real-world static training: current static splits are not authoritative "
            "signer-held-out data. See REAL_WORLD_TRAINING.md. Pass --research-only only for "
            "a non-deployable experiment."
        )
    if LightweightStaticSTGCN is None:
        return
        
    set_seed(42)
    os.makedirs(CKPT_DIR, exist_ok=True)
    
    print("Loading data...")
    train_data_path = os.path.join(PROCESSED_DIR, "static_train_data.npy")
    train_labels_path = os.path.join(PROCESSED_DIR, "static_train_labels.npy")
    val_data_path = os.path.join(PROCESSED_DIR, "static_validation_data.npy")
    val_labels_path = os.path.join(PROCESSED_DIR, "static_validation_labels.npy")
    
    if not os.path.exists(train_data_path):
        print("Data not found. Please run build_static_tensors.py first.")
        return
        
    X_train = np.load(train_data_path)
    y_train = np.load(train_labels_path)
    X_val = np.load(val_data_path)
    y_val = np.load(val_labels_path)
    
    # ST-GCN typically expects (N, C, T, V, M)
    # Our data is (N, 1, V, C) because target_frames=1
    # For a temporal ST-GCN we repeat T=16.
    T = 16
    X_train = np.tile(X_train, (1, T, 1, 1))
    X_val = np.tile(X_val, (1, T, 1, 1))
    
    # Move axes: (N, T, V, C) -> (N, C, T, V)
    X_train = np.transpose(X_train, (0, 3, 1, 2))
    X_val = np.transpose(X_val, (0, 3, 1, 2))
    
    # Add M dimension -> (N, C, T, V, 1)
    X_train = np.expand_dims(X_train, axis=-1)
    X_val = np.expand_dims(X_val, axis=-1)
    
    with open(os.path.join(OUTPUTS_DIR, "static_class_map.json"), 'r') as f:
        class_map = json.load(f)
    num_classes = len(class_map)
    
    class_counts = np.bincount(y_train, minlength=num_classes)
    total_samples = len(y_train)
    weights = total_samples / (num_classes * (class_counts + 1e-5))
    weights = np.clip(weights, 0.1, 10.0)
    tensor_weights = torch.FloatTensor(weights)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cpu':
        cores = os.cpu_count()
        torch.set_num_threads(cores)
        print(f"Optimizing CPU performance using {cores} cores.")
    tensor_weights = tensor_weights.to(device)
    
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    try:
        # C=4 due to added geometric distance feature
        model = LightweightStaticSTGCN(
            in_channels=4,
            num_class=num_classes,
            graph_args=None,
            dropout=0.40,
        ).to(device)
    except Exception as e:
        print(f"Failed to instantiate ST-GCN: {e}")
        return
        
    criterion = nn.CrossEntropyLoss(weight=tensor_weights, label_smoothing=0.08)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    best_f1 = 0.0
    start_epoch = 0
    stale_epochs = 0
    
    latest_ckpt_path = os.path.join(CKPT_DIR, "static_stgcn_latest.pth")
    best_ckpt_path = os.path.join(CKPT_DIR, "static_stgcn_best.pth")
    
    if os.path.exists(latest_ckpt_path):
        print(f"Resuming from checkpoint {latest_ckpt_path}...")
        checkpoint = torch.load(latest_ckpt_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_f1 = checkpoint['best_f1']
        print(f"Resumed at epoch {start_epoch} with Best F1: {best_f1:.4f}")
        
    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs) 
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        all_preds = []
        all_labels = []
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        val_f1 = f1_score(all_labels, all_preds, average='macro')
        val_acc = accuracy_score(all_labels, all_preds)
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss/len(train_loader):.4f} - Val Loss: {val_loss/len(val_loader):.4f} - Val Acc: {val_acc:.4f} - Val F1: {val_f1:.4f}")
        
        scheduler.step(val_f1)
        
        # Always save latest
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_f1': best_f1,
        }, latest_ckpt_path)
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            stale_epochs = 0
            torch.save(model.state_dict(), best_ckpt_path)
            print("  --> Best model saved!")
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            print(f"Early stopping after {patience} stale epochs.")
            break
            
    print(f"Training complete. Best Validation Macro F1: {best_f1:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--research-only", action="store_true")
    args = parser.parse_args()
    train_stgcn(research_only=args.research_only, epochs=args.epochs, patience=args.patience)
