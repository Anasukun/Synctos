import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, confusion_matrix
from stgcn_models.stgcn import STGCN
from bim_graph.graph_definition import NUM_NODES

GRAPH_OUT = "data/processed/graphs"
CHECKPOINT_DIR = "outputs/checkpoints"

class AugmentedSignDataset(Dataset):
    def __init__(self, X, y, augment=True):
        self.X = X
        self.y = y
        self.augment = augment
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        x_item = self.X[idx].clone()
        y_item = self.y[idx]
        
        if self.augment:
            # 1. Random Spatial Shift (Move the skeleton slightly)
            shift = (torch.rand(3, 1, 1, 1) - 0.5) * 0.1
            x_item = x_item + shift
            
            # 2. Random Gaussian Noise (Simulate webcam jitter)
            noise = torch.randn_like(x_item) * 0.01
            x_item = x_item + noise
            
            # 3. Random Temporal Shift (Speed up or delay the gesture)
            shift_t = torch.randint(-5, 6, (1,)).item()
            if shift_t != 0:
                x_item = torch.roll(x_item, shifts=shift_t, dims=1)
                
        return x_item, y_item

from scripts.dataset_utils import load_split_data, build_label_map, load_label_map

def train():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    # 1. Build label map from train set
    train_labels_path = os.path.join(GRAPH_OUT, "train_motion_labels.json")
    if not os.path.exists(train_labels_path):
        print(f"No training data found at {train_labels_path}. Run build_graph_tensors.py first.")
        return
        
    label_to_idx = build_label_map(train_labels_path)
    num_classes = len(label_to_idx)
    
    # 2. Load the pre-built graph tensors
    print("Loading data splits...")
    X_train, y_train = load_split_data("train_augmented", "motion", label_to_idx)
    X_val, y_val = load_split_data("validation", "motion", label_to_idx)
    print(f"Train samples: {X_train.shape[0]}, Val samples: {X_val.shape[0]}")
    
    if X_train is None:
        print("Failed to load training tensors.")
        return

    

    # Use Augmented Dataset for Training (augment=True)
    train_dataset = AugmentedSignDataset(X_train, y_train, augment=True)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    
    # Use Standard Dataset for Validation (augment=False)
    val_dataset = AugmentedSignDataset(X_val, y_val, augment=False)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    

    # Calculate class weights
    class_counts = np.bincount(y_train, minlength=num_classes)
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / np.min(class_weights) # normalize
    class_weights = np.clip(class_weights, 1.0, 10.0) # cap at 10.0
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

    model = STGCN(in_channels=3, num_class=num_classes, graph_args=None)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.1)
    
    # Optimizer and Scheduler
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    
    epochs = 52
    start_epoch = 0
    best_macro_f1 = 0.0
    
    latest_checkpoint_path = os.path.join(CHECKPOINT_DIR, "motion_stgcn_latest.pth")
    if os.path.exists(latest_checkpoint_path):
        print(f"Resuming training from latest checkpoint: {latest_checkpoint_path}")
        checkpoint = torch.load(latest_checkpoint_path, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        # Backwards compatibility: fallback to 0 if best_macro_f1 not in checkpoint
        best_macro_f1 = checkpoint.get('best_macro_f1', 0.0)
        
        # Override optimizer LR manually since landscape changed
        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.0005
            print(f"Overriding learning rate to {param_group['lr']}")
    else:
        print("Starting fresh training run.")
        
    epochs_to_run = 50
    target_epochs = start_epoch + epochs_to_run
    print(f"Starting Augmented Motion ST-GCN training for {num_classes} classes. Target: {target_epochs} epochs.")
    for epoch in range(start_epoch, target_epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        model.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                out = model(X_batch)
                _, pred = torch.max(out, 1)
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())
                
        acc = np.mean(np.array(all_preds) == np.array(all_targets))
        macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        
        # Per-class accuracy logging
        cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))
        class_accs = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
        valid_classes = cm.sum(axis=1) > 0
        zero_acc_classes = np.sum((class_accs == 0) & valid_classes)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{epochs} - LR: {current_lr:.6f} - Loss: {total_loss/len(train_loader):.4f} - Val Acc: {acc:.4f} - Macro F1: {macro_f1:.4f} - Classes w/ 0% Acc: {zero_acc_classes}")
        
        # Step the scheduler based on Validation Macro F1
        scheduler.step(macro_f1)
        
        # Save latest checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_macro_f1': best_macro_f1
        }, latest_checkpoint_path)
        
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "motion_stgcn_best.pth"))
            
    print("Training complete. Best checkpoint saved.")

if __name__ == "__main__":
    train()
