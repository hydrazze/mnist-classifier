import torch
from torchvision.datasets import MNIST

train_dataset = MNIST(
    root="./data",
    train=True,
    download=True
)

test_dataset = MNIST(
    root="./data",
    train=False,
    download=True
)

def load_data():
    X = train_dataset.data
    y = train_dataset.targets
    X_test = test_dataset.data
    y_test = test_dataset.targets
    
    X = X.reshape((X.shape[0], X.shape[1] * X.shape[2])).float() / 255
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1] * X_test.shape[2])).float() / 255
    
    mask = torch.randperm(len(X))
    X_train, y_train = X[mask[:50000]], y[mask[:50000]]
    X_val, y_val = X[mask[50000:]], y[mask[50000:]]
    
    return X_train, y_train, X_val, y_val, X_test, y_test