# MNIST Classifier

Handwritten digit classification using a multi-layer perceptron (MLP) implemented in PyTorch.

The project covers the full neural network training pipeline, from data preprocessing to inference using saved model weights.

## Features

- MNIST data preprocessing and train/validation/test split
- Mini-batch training with DataLoader
- Batch Normalization and Dropout
- Adam optimizer and learning rate scheduling
- Early Stopping based on validation loss
- Model checkpoint saving and loading
- Training metrics visualization
- Inference on individual MNIST images

## Model architecture

```
Input (784)
Linear (784 → 256)
BatchNorm1d
ReLU
Dropout (0.2)
Linear (256 → 128)
BatchNorm1d
ReLU
Dropout (0.2)
Linear (128 → 10)
```

## Results

| Model | Best Val Accuracy | Test Accuracy |
|---|---:|---:|
| Baseline MLP | 96.73% | 96.85% |
| Tuned baseline | 97.90% | 98.14% |
| Regularized MLP | 98.28% | — |
| Regularized MLP + Early Stopping | 98.39% | — |

The final checkpoint was selected based on validation loss at epoch 10, with a validation accuracy of 98.28%.

Final test evaluation of the regularized model is planned separately.

Detailed experiment results are available in [experiments.md](experiments.md).

## Training curves

![Training and validation loss](plots/loss.png)

![Validation accuracy](plots/accuracy.png)

## Installation

```bash
git clone https://github.com/hydrazze/mnist-classifier.git
cd mnist-classifier
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Train the model:

```bash
python main.py
```

The MNIST dataset is downloaded automatically. The best model weights are saved to `checkpoints/best_model.pt`.

Run inference:

```bash
python predict.py
```

You can also download the pretrained checkpoint from GitHub Releases and place it in the `checkpoints/` directory to run inference without training.

## Project structure

```
mnist-classifier/
├── data.py
├── model.py
├── train.py
├── main.py
├── predict.py
├── visualize.py
├── plots/
├── experiments.md
├── requirements.txt
└── README.md
```

## Future improvements

- Support for custom handwritten digit images
- Final test evaluation of the regularized model