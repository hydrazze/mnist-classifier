import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    history = []
    optimizer = optim.Adam(params=model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    for epoch in range(epochs):
        loss_of_batches = []
        model.train()
        for (Xb, yb) in train_loader:
            optimizer.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss_of_batches.append(loss.item() * Xb.size(0))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = criterion(val_logits, y_val)

            val_pred = val_logits.argmax(dim=1)
            val_accuracy = (val_pred == y_val).float().mean()
        history.append({
            "epoch": epoch,
            "train_loss": sum(loss_of_batches) / len(X_train),
            "val_loss": val_loss.item(),
            "val_accuracy": val_accuracy.item()
        })
        scheduler.step()
    
    return history

def evaluate_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        logits = model(X_test)
    pred = logits.argmax(dim=1)
    accuracy = (pred == y_test).float().mean()
    
    return accuracy.item()
        