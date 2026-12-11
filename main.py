import torch

from model import MLP
from data import load_data
from train import train_model, evaluate_model

torch.manual_seed(42)

X_train, y_train, X_val, y_val, X_test, y_test = load_data()
model = MLP()
history = train_model(model, X_train, y_train, X_val, y_val, 10, 64, 1e-3)
print(history)
# accuracy_test = evaluate_model(model, X_test, y_test)
# print(accuracy_test)