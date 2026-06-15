# Handwritten Digit Recognition — Neural Network

A deep learning pipeline built with **PyTorch** to classify handwritten digits from the MNIST dataset. The project includes a fully configurable MLP (Multilayer Perceptron), a CNN baseline, systematic hyperparameter tuning, and full test evaluation with a confusion matrix.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Hyperparameter Analysis](#hyperparameter-analysis)
- [Best Model](#best-model)
- [Results](#results)
- [Requirements](#requirements)
- [How to Run](#how-to-run)

---

## Overview

| Item | Detail |
|---|---|
| Task | Multi-class image classification (digits 0–9) |
| Dataset | MNIST (via CSV) |
| Framework | PyTorch |
| Models | MLP, CNN |
| Optimizer | SGD |
| Loss | CrossEntropyLoss |
| Epochs | 20 |

---

## Project Structure

```
digit_recognition/
│
├── mnist_data/
│   └── train.csv               # MNIST dataset
│
├── digit_recognition_NN.ipynb  # Main notebook
│
├── training_plots.png          # Loss & accuracy curves (best model)
├── lr_analysis.png             # Learning rate comparison
├── batch_analysis.png          # Batch size comparison
├── neurons_analysis.png        # Neuron count comparison
├── layers_analysis.png         # Layer depth comparison
├── best_model_curves.png       # Best model training curves
├── confusion_matrix.png        # Test set confusion matrix
└── predictions.png             # Sample predictions grid (5×5)
```

---

## Dataset

- **Source:** MNIST handwritten digits loaded from `mnist_data/train.csv`
- **Input size:** 28×28 = 784 pixels per image, normalized to [0, 1]
- **Classes:** 10 (digits 0–9), balanced across all splits

| Split | Size | Ratio |
|---|---|---|
| Train | 25,200 | 60% |
| Validation | 8,400 | 20% |
| Test | 8,400 | 20% |

Splitting was done with `stratify=y` to preserve class balance in all sets.

---

## Model Architecture

### MLP — `MNISTNetwork`

A flexible, fully-connected network built with `nn.Sequential`. Architecture is configurable via `layer_sizes`.

```
Input (784) → Linear → ReLU → Linear → ReLU → ... → Linear → Output (10)
```

> No ReLU after the final layer — raw logits are passed to `CrossEntropyLoss`.

### CNN — `CNNModel`

A convolutional network trained on reshaped input `(-1, 1, 28, 28)`, used as a performance baseline compared to the best MLP configuration.

---

## Hyperparameter Analysis

Each hyperparameter was swept independently over 20 epochs, with all others held at default values. Final validation accuracy was used as the selection criterion.

### Learning rate

| LR | Observation |
|---|---|
| 0.001 | Slow convergence |
| **0.01** | ✅ Fast, stable, highest accuracy |
| 0.05 | Unstable validation, large train/val gap |
| 0.1 | More stable than 0.05 but larger gap |

### Batch size

| Batch | Observation |
|---|---|
| 16 | Unstable validation, large gap |
| 32 | Less unstable, smaller gap |
| **64** | ✅ Stable, good accuracy, reasonable gap |
| 256 | Slower, more unstable |
| 1024 | Very slow, very unstable |

### Neurons per hidden layer

| Neurons | Observation |
|---|---|
| 32 | Stable but lowest accuracy |
| 128 | Stable but low accuracy |
| **256** | ✅ Best accuracy, smaller train/val gap |
| 512 | Similar to 256 but slightly larger gap |

### Number of hidden layers

| Layers | Observation |
|---|---|
| 1 | Lowest accuracy |
| 2 | Better but still lower |
| **3** | ✅ High accuracy, stable |
| 4 | High accuracy but less stable than 3 |

---

## Best Model

```python
BEST_LAYER_SIZES = [784, 256, 256, 256, 10]
BEST_LR          = 0.01
BEST_BATCH       = 64
```

```
784 → 256 (ReLU) → 256 (ReLU) → 256 (ReLU) → 10
```

Trained for 20 epochs using SGD with `lr=0.01` and batch size 64.

---

## Results

- **Test evaluation** performed on the held-out 20% split using the best MLP model
- **Confusion matrix** saved to `confusion_matrix.png`
- **CNN** trained with the same pipeline for comparison against the best MLP
- Prediction grid (5×5) saved to `predictions.png` — correct predictions in green, wrong in red

---

## Requirements

```
python >= 3.8
torch
torchvision
numpy
pandas
scikit-learn
matplotlib
seaborn
```

Install all dependencies:

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn
```

---

## How to Run

1. Clone the repository and place `train.csv` inside `mnist_data/`
2. Open `digit_recognition_NN.ipynb` in Jupyter
3. Run all cells in order:
   - Data loading & preprocessing
   - Model preparation
   - Hyperparameter analysis (lr → batch → neurons → layers)
   - Best model training
   - Test evaluation & confusion matrix
   - CNN comparison

---

## Technologies

`Python` · `PyTorch` · `scikit-learn` · `NumPy` · `pandas` · `Matplotlib` · `Seaborn`


