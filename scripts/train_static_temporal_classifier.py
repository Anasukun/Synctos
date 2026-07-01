import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score
import json
from static_preprocessing import preprocess_static_sample

PROCESSED_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\data\processed"
OUTPUTS_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs"
CKPT_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")

class StaticTemporalClassifier(nn.Module):
    def __init__(self, input_dim=150, hidden_dim=128, num_classes=44):
        super(StaticTemporalClassifier, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, num_layers=2, dropout=0.3)
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # x is (batch, frames, V, C)
        batch_size = x.size(0)
        frames = x.size(1)
        x = x.view(batch_size, frames, -1) # (batch, frames, V*C)
        out, (hn, cn) = self.lstm(x)
        out = self.fc(out[:, -1, :]) # Take last step
        return out

def train_temporal():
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
    
    # Preprocessing already returned (batch, 1, 50, 3) because target_frames was 1 for MLP.
    # To use a temporal classifier on this extracted data, we repeat the frame to length 16.
    X_train = np.tile(X_train, (1, 16, 1, 1))
    X_val = np.tile(X_val, (1, 16, 1, 1))
    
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
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    input_dim = int(np.prod(X_train.shape[2:]))
    try:
        model = StaticTemporalClassifier(input_dim=50*4, num_classes=num_classes).to(device)
    except Exception as e:
        print(f"Failed to instantiate Temporal Classifier: {e}")
        return
    criterion = nn.CrossEntropyLoss(weight=tensor_weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    best_f1 = 0.0
    epochs = 50
    start_epoch = 0
    
    latest_ckpt_path = os.path.join(CKPT_DIR, "static_temporal_latest.pth")
    best_ckpt_path = os.path.join(CKPT_DIR, "static_temporal_best.pth")
    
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
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_f1': best_f1,
        }, latest_ckpt_path)
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), best_ckpt_path)
            print("  --> Best model saved!")
            
    print(f"Training complete. Best Validation Macro F1: {best_f1:.4f}")

if __name__ == "__main__":
    train_temporal()
