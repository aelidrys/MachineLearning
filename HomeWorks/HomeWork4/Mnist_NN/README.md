# 3-Layer Neural Network from Scratch in NumPy

A lightweight implementation of a Fully Connected Multi-Layer Perceptron (MLP) built strictly from first principles using **NumPy** to classify handwritten digits from the MNIST dataset ($28 \times 28$ grayscale images). 

This project demonstrates vectorization, analytical backpropagation calculus, numerical stability safeguards, and mini-batch gradient descent without relying on high-level deep learning frameworks like PyTorch or TensorFlow.

---

## Network Architecture & Mathematical Formulation

The network consists of an input layer, two hidden layers with $\tanh$ activation, and a multi-class softmax output layer.

$$\text{Input } (784) \longrightarrow \text{Dense}(20) + \tanh \longrightarrow \text{Dense}(15) + \tanh \longrightarrow \text{Dense}(10) + \text{Softmax}$$

| Layer | Dimensions | Weight Shape ($W$) | Bias Shape ($b$) | Activation Function |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | $B \times 784$ | — | — | — |
| **Hidden 1** | $B \times 20$ | $(784, 20)$ | $(1, 20)$ | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ |
| **Hidden 2** | $B \times 15$ | $(20, 15)$ | $(1, 15)$ | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ |
| **Output** | $B \times 10$ | $(15, 10)$ | $(1, 10)$ | $\text{Softmax}(z_k) = \frac{e^{z_k}}{\sum_{j} e^{z_j}}$ |

*Where $B = 32$ represents the mini-batch size.*

---

## Core Machine Learning Concepts

### Forward Propagation
For a batch $X \in \mathbb{R}^{B \times 784}$:
1. **Layer 1:** 
   $$net_1 = X W_1 + b_1 \quad \implies \quad out_1 = \tanh(Z_1)$$
2. **Layer 2:** 
   $$net_2 = A_1 W_2 + b_2 \quad \implies \quad out_2 = \tanh(net_2)$$
3. **Output Layer:** 
   $$net_3 = A_2 W_3 + b_3 \quad \implies \quad \hat{Y} = out_3 = \text{Softmax}(net_3)$$

### Loss Function & Numerical Stability
Training optimizes Categorical Cross-Entropy Loss:

$$\mathcal{L}(Y, \hat{Y}) = -\frac{1}{B} \sum_{i=1}^{B} \sum_{k=1}^{10} Y_{ik} \log(\hat{Y}_{ik} + \epsilon)$$

* **Softmax Stability:** Subtracting the maximum value per row ($\max(Z)$) prevents numerical overflow when exponentiating large values:
  $$\text{Softmax}(Z)_i = \frac{e^{Z_i - \max(Z)}}{\sum_j e^{Z_j - \max(Z)}}$$
* **Log Stability:** Adding $\epsilon = 10^{-15}$ prevents $\log(0)$ evaluation errors during backpropagation.

<image src="../statics/forword.png" width=1000></image>

### Analytical Backpropagation & Gradient Calculus
Using the chain rule, gradients are efficiently computed back through each layer:

1. **Output Gradient (Combined Softmax + Cross-Entropy):**
   $$\delta_3 = \frac{\partial \mathcal{L}}{\partial net_3} = out_3 - Y$$
   $$\frac{\partial \mathcal{L}}{\partial W_3} = out_2^T \delta_3, \quad \frac{\partial \mathcal{L}}{\partial b_3} = \sum \delta_3$$

2. **Hidden Layer 2 Gradient:**
   $$\delta_2 = \frac{\partial \mathcal{L}}{\partial net_2} = (\delta_3 W_3^T) \odot (1 - out_2^2)$$
   $$\frac{\partial \mathcal{L}}{\partial W_2} = out_1^T \delta_2, \quad \frac{\partial \mathcal{L}}{\partial b_2} = \sum \delta_2$$

3. **Hidden Layer 1 Gradient:**
   $$\delta_1 = \frac{\partial \mathcal{L}}{\partial net_1} = (\delta_2 W_2^T) \odot (1 - out_1^2)$$
   $$\frac{\partial \mathcal{L}}{\partial W_1} = X^T \delta_1, \quad \frac{\partial \mathcal{L}}{\partial b_1} = \sum \delta_1$$

*Note: The derivative of $\tanh(a)$ is analytically computed as $1 - a^2$.*

---

## File Structure

```text
├── mnist_data_utils.py  # Data fetching, NumPy array conversion, and loading logic
├── MultiClassfier.py    # Custom Neural Network class (forward, backward, updates)
├── main.py              # CLI, data preprocessing, training loop, and evaluation
├── model.pickle         # Save the trained model as pickle object 
└── data/                # Local cache directory for x.npy and y.npy arrays
```