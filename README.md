# Neural Networks from Scratch with NumPy

A comprehensive implementation of fully-connected neural networks built entirely from scratch using NumPy, without relying on deep learning frameworks. This project demonstrates the fundamental principles of neural network architecture, forward propagation, backpropagation, and various optimization techniques.

## Overview

This repository contains an educational implementation of neural networks as part of a Deep Learning course assignment. The implementation includes:

- **Modular Layer Architecture**: Separate forward and backward passes for each layer
- **Multiple Layer Types**: Affine (fully-connected), ReLU, Softmax, and custom activation layers
- **Backpropagation Algorithm**: Complete gradient computation and chain rule implementation
- **Optimization Methods**: SGD, Momentum, Adam, and RMSprop optimizers
- **Training Framework**: Solver class for managing training loops and hyperparameter tuning
- **Gradient Checking**: Numerical gradient verification tools
- **Real-world Applications**: Examples on MNIST and California Housing datasets

## Project Structure

```
Neural-Networks-from-Scratch-by-Numpy/
├── Neural_Networks_from_scratch_with_numpy.ipynb  # Main notebook with complete implementation and examples
├── README.md                                        # This file
├── data/
│   └── MNIST/
│       └── raw/                                    # MNIST dataset files
│           ├── t10k-images-idx3-ubyte
│           ├── t10k-labels-idx1-ubyte
│           ├── train-images-idx3-ubyte
│           └── train-labels-idx1-ubyte
└── utils/
    ├── data.py                  # Data loading and preprocessing utilities
    ├── gradient_check.py        # Numerical gradient checking tools
    ├── optim.py                 # Optimization algorithms (SGD, Momentum, Adam, RMSprop)
    └── solver.py                # Training solver and model management
```

## Key Features

### Layer Implementation
- **Affine Layer**: Fully-connected layer with weight and bias parameters
- **ReLU Activation**: Non-linear activation function
- **Softmax + Loss**: Output layer with cross-entropy loss for classification
- **Custom Layers**: Extensible framework for adding new layer types

### Optimization Algorithms
- **Stochastic Gradient Descent (SGD)**: Basic gradient descent with learning rate
- **Momentum SGD**: Accelerated convergence with momentum term
- **Adam Optimizer**: Adaptive learning rates for each parameter
- **RMSprop**: Root mean square propagation optimizer

### Training & Validation
- **Solver Class**: Manages complete training pipeline
- **Learning Rate Scheduling**: Adjust learning rates during training
- **Regularization**: L2 weight regularization to prevent overfitting
- **Batch Training**: Mini-batch gradient descent implementation

### Utilities
- **Gradient Checking**: Verify backpropagation correctness using numerical gradients
- **Data Loading**: Support for MNIST and California Housing datasets
- **Data Normalization**: Preprocessing utilities for feature scaling

## Getting Started

### Prerequisites
- Python 3.x
- NumPy
- Matplotlib (for visualization)
- pandas
- scikit-learn (for California Housing dataset)
- torchvision (for MNIST dataset)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Mahyar-Abbasi/Neural-Networks-from-Scratch-by-Numpy.git
cd Neural-Networks-from-Scratch-by-Numpy
```

2. Install required packages:
```bash
pip install numpy matplotlib pandas scikit-learn torchvision
```

3. Open the Jupyter notebook:
```bash
jupyter notebook Neural_Networks_from_scratch_with_numpy.ipynb
```

## Usage

The main implementation is contained in the Jupyter notebook. The notebook includes:

1. **Layer Implementations**: Forward and backward pass implementations
2. **Loss Functions**: Cross-entropy loss computation
3. **Network Architecture**: Building complete networks by combining layers
4. **Training Examples**: 
   - Classification on MNIST digit dataset
   - Regression on California Housing dataset
5. **Visualization**: Plots for loss curves, accuracy metrics, and predictions

### Example: Building and Training a Neural Network

```python
from utils.solver import Solver
from utils.optim import Adam

# Create network model
model = TwoLayerNet(input_size, hidden_size, output_size, reg=0.001)

# Create solver with optimizer
solver = Solver(model, data, 
                update_rule='adam',
                optim_config={'learning_rate': 1e-3},
                lr_decay=0.95,
                num_epochs=10,
                batch_size=100,
                print_every=100)

# Train the model
solver.train()
```

## Datasets

- **MNIST**: Handwritten digit classification (28x28 images, 10 classes)
  - Located in `data/MNIST/raw/`
  - Automatically loaded via `utils.data` module

- **California Housing**: Regression task
  - Automatically downloaded from scikit-learn
  - Includes data normalization utilities

## Implementation Details

### Forward & Backward Pass Pattern

Each layer implements the following interface:

```python
def layer_forward(x, w, b):
    # Compute output
    out = ...
    # Cache values needed for backward pass
    cache = (x, w, b, ...)
    return out, cache

def layer_backward(dout, cache):
    # Unpack cache
    x, w, b, ... = cache
    # Compute gradients
    dx = ...
    dw = ...
    db = ...
    return dx, dw, db
```

### Backpropagation

The implementation uses the chain rule to compute gradients through the entire network:
- Upstream gradients are propagated backward through each layer
- Local gradients are computed based on cached forward pass values
- Parameter gradients are accumulated for optimization

## Course Information

**Course**: Deep Learning - Micro Master
**Instructor**: Dr. Beigy
**Assignment**: HW2 - Neural Network Implementation (70 points)
**Author**: Mahyar Abbasi

## Learning Outcomes

After studying this implementation, you will understand:
- How neural networks work at the mathematical level
- The mechanics of forward propagation
- The chain rule and backpropagation algorithm
- How different optimization algorithms work
- The role of hyperparameters in training
- How to debug neural networks using gradient checking

## References

This implementation follows principles from:
- CS231n: Convolutional Neural Networks for Visual Recognition
- Deep Learning textbooks covering backpropagation and optimization
- Standard neural network architecture design patterns

## Notes

- This is an educational implementation prioritizing clarity over performance
- For production use, consider using established frameworks (PyTorch, TensorFlow, JAX)
- Gradient checking is crucial when implementing new layers - always verify correctness

## License

This project is created for educational purposes as part of a course assignment.