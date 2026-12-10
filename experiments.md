# Experiments

## 1. Baseline MLP

First run on MNIST using a simple fully connected network (784 → 256 → 128 → 10) with ReLU. No BatchNorm, Dropout or early stopping yet.

Training setup:
- Train / validation / test: 50,000 / 10,000 / 10,000 images
- Adam, learning rate: 0.01
- Batch size: 64, epochs: 10
- Loss: CrossEntropyLoss
- Seed: 42

StepLR was configured with step_size=20 and gamma=0.5, so the learning rate stayed unchanged during this run.

| Epoch | Train loss | Val loss | Val accuracy |
|---:|---:|---:|---:|
| 1 | 0.2601 | 0.2049 | 94.40% |
| 2 | 0.1574 | 0.1619 | 95.84% |
| 3 | 0.1339 | 0.1768 | 95.45% |
| 4 | 0.1213 | 0.2309 | 94.77% |
| 5 | 0.1067 | 0.1567 | 96.29% |
| 6 | 0.0990 | 0.1668 | 96.35% |
| 7 | 0.0995 | 0.1711 | 96.56% |
| 8 | 0.0819 | 0.1675 | 96.48% |
| 9 | 0.0880 | 0.2239 | 96.21% |
| 10 | 0.0839 | 0.1838 | 96.73% |

**Test accuracy: 96.85%.**

Training loss went down, but validation loss fluctuated. The best validation loss was at epoch 5, while accuracy peaked at epoch 10. The learning rate might be too high.

Next run: try lr=0.001 with the same architecture and compare validation metrics. After that, add BatchNorm and Dropout.
