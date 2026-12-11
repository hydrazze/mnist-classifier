import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr, patience=5, min_delta=1e-4):
    history = []
    optimizer = optim.Adam(params=model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    best_val_loss, best_state, best_epoch, counter = float('inf'), None, 0, 0
    for epoch in range(1, epochs+1):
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
        if val_loss.item() < best_val_loss - min_delta:
            best_val_loss, best_epoch, counter = val_loss.item(), epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            counter += 1
            if counter >= patience:
                print(f'Ранняя остановка на {epoch} эпохе, лучший лосс: {best_val_loss}')
                break
        scheduler.step()
    if best_state is not None:
        model.load_state_dict(best_state)
        Path("checkpoints").mkdir(exist_ok=True)
        torch.save(model.state_dict(), "checkpoints/best_model.pt")
    return history, best_epoch, best_val_loss

def evaluate_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        logits = model(X_test)
    pred = logits.argmax(dim=1)
    accuracy = (pred == y_test).float().mean()
    
    return accuracy.item()
        