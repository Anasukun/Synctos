import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from stgcn_models.stgcn import STGCN
from scripts.dataset_utils import load_split_data, load_label_map

def tiny_overfit_test():
    label_to_idx = load_label_map()
    if label_to_idx is None:
        print("Run build_graph_tensors.py and train script first to generate class map.")
        return
        
    num_classes = len(label_to_idx)
    
    # Load just a few samples
    X_train, y_train = load_split_data("train", "motion", label_to_idx)
    if X_train is None:
        print("No training data found.")
        return
        
    # Take first 16 samples
    X_tiny = X_train[:16]
    y_tiny = y_train[:16]
    
    print(f"Running tiny overfit test on {len(X_tiny)} samples...")
    
    dataset = TensorDataset(X_tiny, y_tiny)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    model = STGCN(in_channels=3, num_class=num_classes, graph_args=None)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    epochs = 100
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, pred = torch.max(out, 1)
            correct += (pred == y_batch).sum().item()
            
        acc = correct / len(X_tiny)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f} - Acc: {acc:.4f}")
            
    print("Tiny overfit test complete.")
    if acc > 0.95:
        print("SUCCESS: Model successfully overfit the tiny dataset!")
    else:
        print("FAILURE: Model failed to overfit. Check the architecture, graph structure, or gradients.")

if __name__ == "__main__":
    tiny_overfit_test()
