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

## 2. Lower learning rate

Same MLP architecture as the baseline, without BatchNorm or Dropout.

Changes:
- Learning rate: 0.01 → 0.001
- Scheduler step size: 20 → 4

Results:
- Final train loss: 0.00438
- Best validation loss: 0.07945 (epoch 9)
- Best validation accuracy: 97.90%
- Test accuracy: 98.14%

Training became more stable, and the number of test errors dropped from 315 to 186. Validation loss stopped improving consistently after epoch 5, while training loss continued to decrease.

The next experiment will introduce BatchNorm and Dropout while keeping the current training configuration unchanged.

## 3. BatchNorm and Dropout

Added BatchNorm1d and Dropout (p=0.2) to both hidden layers. Training settings remain the same as in Experiment 2.

Results:
- Final train loss: 0.03233
- Best validation loss: 0.05833
- Best validation accuracy: 98.28%

Training loss is higher than in the previous experiment, but validation loss and accuracy improved. The model also shows more stable validation performance.

Next step: implement Early Stopping and save the best model weights.

## 4. Early Stopping

Extended training to 50 epochs and added Early Stopping with patience=5 and min_delta=0.0001. The best model state is restored after training and saved to a checkpoint.

Results:
- Training stopped at epoch 15
- Best epoch: 10
- Best validation loss: 0.05833
- Validation accuracy at best epoch: 98.28%
- Highest validation accuracy: 98.39% (epoch 15)

Training loss continued to decrease, but validation loss did not improve after epoch 10. Early Stopping worked as expected and restored the model with the lowest validation loss.