import torch

from model import MLP
from data import load_data
from train import train_model, evaluate_model
from visualize import plot_history

torch.manual_seed(42)

X_train, y_train, X_val, y_val, X_test, y_test = load_data()
model = MLP()
history, best_epoch, best_val_loss = train_model(model, X_train, y_train, X_val, y_val, 50, 64, 1e-3, 5, 1e-4)
val_accuracy = evaluate_model(model, X_val, y_val)
print(f"Completed epochs: {len(history)}")
print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Validation accuracy: {val_accuracy:.2%}")

plot_history(history, best_epoch)