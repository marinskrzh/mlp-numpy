# MLP from scratch

A minimal 2-layer feedforward neural network for XOR binary classification, built with **NumPy only**.

## Features

- Forward/backward propagation with mini-batch SGD
- 3 activations for hidden layer: sigmoid, ReLU, tanh
- Xavier initialization, BCE loss, early stopping
- Metrics: accuracy, precision, recall, F1, confusion matrix
- Saved models and Jupyter visualization

## Structure

```
src/
  data.py      — XOR data generation
  model.py     — NeuralNetwork class
  train.py     — training loop (mini-batch SGD)
  metrics.py   — classification metrics
visualize.ipynb — decision boundary plots
main.py        — train & save all 3 models
```

## Setup & Usage

```bash
python3 -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows

pip install -r requirements.txt

python main.py                              # train all models
jupyter notebook src/visualize.ipynb        # view results
```
