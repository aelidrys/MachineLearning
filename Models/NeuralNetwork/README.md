# Neural Network (Not complete in progress!!!)
[⬅️ Back to Main ML Portfolio](../../README.md)

---
## what is neural network?
A **neural network** is a machine learning program, or model, that makes decisions in a manner similar to the human brain, by using processes that mimic the way biological neurons work together to identify phenomena, weigh options and arrive at conclusions. 

<img src="imgs/nn_brain.png" width=800px>

---
## Neural Network prerequests
- #### Linear Regression [MyDocs](../LinearRegression/README.md)
- #### Graph Theory
  <img src="imgs/graph_threory.png" width=400>

- #### Chain Rule derivative
  ![](imgs/chain-rule.jpg)
  ![](imgs/chain-rule-extended.jpg)

---
## Why Neural Network?
#### Neural Network come to resolve the limitations of teaditional Regression models
- ###### Regression models like **linear regression** and **logistic regression** are not capable of learning **non-linear** patterns, complex interactions, or hierarchical representations.
- ###### Regression models can use techniques like **polynomial features** to capture **non-linear** patterns, but this often leads to increased computational time and model complexity.
- ###### Regression models struggle with High-Dimensional Data **Neural Network** can handle high-dimensional input, such as images, audio, or sequences.
---

## Neural Network Structer
##### $\longrightarrow$ Neural Network start from a linear regression model
##### $\longrightarrow$ lets represent the Linear Regresion as a graph
<img src="imgs/LR_graph.png" width=500>

##### $\longrightarrow$ Neural networks start from the foundation of linear models like linear regression, and extend them by adding hidden layers and non-linear activation functions, allowing them to learn more complex patterns.

##### $\longrightarrow$ In the graph below, we extend the linear regression model by adding a hidden layer in the middle. Without apply any activation function.
<img src="imgs/nn_structur1.png" width=800>

##### $\longrightarrow$ Since we do not apply any activation function, the overall transformation remains linear:

##### $O = w5*y1 + w6*y2$

##### $O = w5*(x1*w1+w2*x2+b1) + w6*(x1*w3+w4*x2+b2)$

##### $O = x1*w1*w5 + x2*w2*w5 + b1*w5 + x1*w3*w6 + x2*w4*w6 + b2*w6$

##### $\longrightarrow$ For example `x1*w1*w5` it still a linear transformation and we can summarize `w1*w5` in `w` => `x1*w1*w5` = `x1*w` just a single `w` can do the same effect so it still a linear regression model

##### $\longrightarrow$ But we need to make it a non-linear transformation this is why we add activation functions

<img src="imgs/nn_structur2.png" width=1000>


### Neural Networks Layers and Neurons
#### A neural network consists of a set of layers, and each layer contains a number of neurons.

- ###### **First layer:** is the input layer. It contains all the input features, with each feature represented by a **neuron**.

- ###### **Last layer:** is the **output layer**. It contains the output **probabilities**. The output may consist of a single value, as in **linear regression**, or multiple values like in **classification** tasks where there are two or more classes. Each output probability is represented by a **neuron**.

- ###### **Middle layers:** are called **hidden layers**. The number of hidden layers and the number of neurons in each layer are not fixed. They are typically chosen based on experience and experimentation to best fit the problem being solved. In the neurons of the hidden layers, we apply a non-linear function called an activation function.

---
### Feed forword (practice examlple)
##### $\longrightarrow$ Let's assume that the activation function f is the square function: $f(x) = x^2$


<img src="imgs/forword1.png" width=1000>

##### $\longrightarrow$ The previous graph shows the feed forword of one example this is way $N = 1$
##### $\longrightarrow$ Here is the feed forword results.

<img src="imgs/forword2.png" width=700>

### backword (practice examlple)

##### $\longrightarrow$ When a neural network makes a prediction, it is rarely 100% correct. **Backpropagation** is the process of figuring out exactly who to "blame" for that error.
##### $\longrightarrow$ We do this by walking backward through the network, from the final output back to the starting weights and biases. At each step, we use the **Chain Rule**.

##### $\longrightarrow$ The Chain Rule simply says:
##### **Total Blame = (Blame from the step ahead) × (How much this specific step changed things)**
##### $\longrightarrow$ Or in math terms:
##### **Final Gradient = (Upstream Gradient) × (Local Gradient)**

---

### The Big Picture: Full Chain Rule Expressions

##### $\longrightarrow$ **1. For Output Weights and Bias ($W2, b2$):**
$$\frac{\partial \text{loss}}{\partial W2_1} = \frac{\partial \text{loss}}{\partial \text{out}} \cdot \frac{\partial \text{out}}{\partial W2_1} = (\text{out} - t) \cdot h1_{\text{out}}$$
$$\frac{\partial \text{loss}}{\partial W2_2} = \frac{\partial \text{loss}}{\partial \text{out}} \cdot \frac{\partial \text{out}}{\partial W2_2} = (\text{out} - t) \cdot h2_{\text{out}}$$

$$\frac{\partial \text{loss}}{\partial b2} = \frac{\partial \text{loss}}{\partial \text{out}} \cdot \frac{\partial \text{out}}{\partial b2} = (\text{out} - t) \cdot 1$$

##### $\longrightarrow$ **2. For Hidden Layer Weights and Bias ($W1, b1$):**
$$\frac{\partial \text{loss}}{\partial W1_1} = \frac{\partial \text{loss}}{\partial \text{out}} \cdot \frac{\partial \text{out}}{\partial h1_{\text{out}}} \cdot \frac{\partial h1_{\text{out}}}{\partial h1_{\text{net}}} \cdot \frac{\partial h1_{\text{net}}}{\partial W1_1} = \frac{\partial \text{loss}}{\partial h1_{\text{net}}} \cdot x_1$$
$$\frac{\partial \text{loss}}{\partial W1_3} = \frac{\partial \text{loss}}{\partial \text{out}} \cdot \frac{\partial \text{out}}{\partial h1_{\text{out}}} \cdot \frac{\partial h1_{\text{out}}}{\partial h1_{\text{net}}} \cdot \frac{\partial h1_{\text{net}}}{\partial W1_3} = \frac{\partial \text{loss}}{\partial h1_{\text{net}}} \cdot x_2$$
$$\frac{\partial \text{loss}}{\partial W1_2} = \frac{\partial \text{loss}}{\partial \text{out}} \cdot \frac{\partial \text{out}}{\partial h2_{\text{out}}} \cdot \frac{\partial h2_{\text{out}}}{\partial h2_{\text{net}}} \cdot \frac{\partial h2_{\text{net}}}{\partial W1_2} = \frac{\partial \text{loss}}{\partial h2_{\text{net}}} \cdot x_1$$
$$\frac{\partial \text{loss}}{\partial W1_4} = \frac{\partial \text{loss}}{\partial \text{out}} \cdot \frac{\partial \text{out}}{\partial h2_{\text{out}}} \cdot \frac{\partial h2_{\text{out}}}{\partial h2_{\text{net}}} \cdot \frac{\partial h2_{\text{net}}}{\partial W1_4} = \frac{\partial \text{loss}}{\partial h2_{\text{net}}} \cdot x_2$$

##### $\longrightarrow$ *Since $b1$ branches into both hidden neurons, its total gradient sums both paths:*
$$\frac{\partial \text{loss}}{\partial b1} = \left( \frac{\partial \text{loss}}{\partial h1_{\text{net}}} \cdot \frac{\partial h1_{\text{net}}}{\partial b1} \right) + \left( \frac{\partial \text{loss}}{\partial h2_{\text{net}}} \cdot \frac{\partial h2_{\text{net}}}{\partial b1} \right) = \frac{\partial \text{loss}}{\partial h1_{\text{net}}} \cdot 1 + \frac{\partial \text{loss}}{\partial h2_{\text{net}}} \cdot 1$$

---

#### Phase 1: Node Gradients (Errors for Outputs and Nets)

<img src="imgs/backword1.png" width=800>

### Step 1: The Final Error (The Upstream Gradient)
##### $\longrightarrow$ First, we calculate the error derivative at the output node:

- ###### **The Network's Guess (`out`):** 1955
- ###### **The True Answer (`t`):** 2000

The loss is $\text{loss} = \frac{1}{2}(\text{out} - t)^2 = \frac{1}{2}\cdot 45^2 = 1012.5$, so its derivative is:

$$\frac{\partial \text{loss}}{\partial \text{out}} = \text{out} - t$$
$$\frac{\partial \text{loss}}{\partial \text{out}} = 1955 - 2000 = -45$$


### Step 2: Going Back to Hidden Layer Outputs ($h1_{\text{out}}$ and $h2_{\text{out}}$)
##### $\longrightarrow$ Multiply upstream blame ($-45$) by the weights in layer W2:

- ###### **For Node h1** ($\frac{\partial \text{out}}{\partial h1_{\text{out}}} = W2_1 = 3$)**:**
$$\frac{\partial \text{loss}}{\partial h1_{\text{out}}} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial h1_{\text{out}}} \right)$$
$$\frac{\partial \text{loss}}{\partial h1_{\text{out}}} = -45 \cdot 3 = -135$$

- ###### **For Node h2** ($\frac{\partial \text{out}}{\partial h2_{\text{out}}} = W2_2 = 2$)**:**
$$\frac{\partial \text{loss}}{\partial h2_{\text{out}}} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial h2_{\text{out}}} \right)$$
$$\frac{\partial \text{loss}}{\partial h2_{\text{out}}} = -45 \cdot 2 = -90$$


### Step 3: Going Back Through the Activation Function ($h1_{\text{net}}$ and $h2_{\text{net}}$)
##### $\longrightarrow$ Multiply by the activation derivative $\frac{\partial}{\partial x}(x^2) = 2x$:

- ###### **For Node h1:**
$$\frac{\partial \text{loss}}{\partial h1_{\text{net}}} = \left( \frac{\partial \text{loss}}{\partial h1_{\text{out}}} \right) \cdot \left( \frac{\partial h1_{\text{out}}}{\partial h1_{\text{net}}} \right)$$
$$\frac{\partial \text{loss}}{\partial h1_{\text{net}}} = -135 \cdot (2 \cdot 14) = -135 \cdot 28 = -3780$$

- ###### **For Node h2:**
$$\frac{\partial \text{loss}}{\partial h2_{\text{net}}} = \left( \frac{\partial \text{loss}}{\partial h2_{\text{out}}} \right) \cdot \left( \frac{\partial h2_{\text{out}}}{\partial h2_{\text{net}}} \right)$$
$$\frac{\partial \text{loss}}{\partial h2_{\text{net}}} = -90 \cdot (2 \cdot 26) = -90 \cdot 52 = -4680$$

---

#### Phase 2: Weights and Biases Gradients

<img src="imgs/backword2.png" width=800>

### Step 4: Going Back to Output Layer Weights and Bias ($W2$ and $b3$)
##### $\longrightarrow$ We multiply the upstream error at the output node ($\frac{\partial \text{loss}}{\partial \text{out}} = -45$) by the local inputs:

- ###### **For Weight $W2_1$ (connected to $h1_{\text{out}} = 196$):**
$$\frac{\partial \text{loss}}{\partial W2_1} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial W2_1} \right) = -45 \cdot 196 = -8820$$

- ###### **For Weight $W2_2$ (connected to $h2_{\text{out}} = 676$):**
$$\frac{\partial \text{loss}}{\partial W2_2} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial W2_2} \right) = -45 \cdot 676 = -30420$$

- ###### **For Bias $b3$ (local gradient $\frac{\partial \text{out}}{\partial b3} = 1$):**
$$\frac{\partial \text{loss}}{\partial b3} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial b3} \right) = -45 \cdot 1 = -45$$


### Step 5: Going Back to Input Layer Weights and Biases ($W1$, $b1$ and $b2$)
##### $\longrightarrow$ We multiply the net errors ($\frac{\partial \text{loss}}{\partial h1_{\text{net}}} = -3780$ and $\frac{\partial \text{loss}}{\partial h2_{\text{net}}} = -4680$) by the input signals ($x_1 = 4$, $x_2 = 3$) and bias input ($1$):

- ###### **The Weights connected to Node h1:**
$$\frac{\partial \text{loss}}{\partial W1_1} = \left( \frac{\partial \text{loss}}{\partial h1_{\text{net}}} \right) \cdot \left( \frac{\partial h1_{\text{net}}}{\partial W1_1} \right) = -3780 \cdot 4 = -15120$$

<br>

$$\frac{\partial \text{loss}}{\partial W1_3} = \left( \frac{\partial \text{loss}}{\partial h1_{\text{net}}} \right) \cdot \left( \frac{\partial h1_{\text{net}}}{\partial W1_3} \right) = -3780 \cdot 3 = -11340$$

- ###### **The Weights connected to Node h2:**
$$\frac{\partial \text{loss}}{\partial W1_2} = \left( \frac{\partial \text{loss}}{\partial h2_{\text{net}}} \right) \cdot \left( \frac{\partial h2_{\text{net}}}{\partial W1_2} \right) = -4680 \cdot 4 = -18720$$

<br>

$$\frac{\partial \text{loss}}{\partial W1_4} = \left( \frac{\partial \text{loss}}{\partial h2_{\text{net}}} \right) \cdot \left( \frac{\partial h2_{\text{net}}}{\partial W1_4} \right) = -4680 \cdot 3 = -14040$$

- ###### **For Bias $b1$ (of node h1, local gradient $\frac{\partial h1_{\text{net}}}{\partial b1} = 1$):**
$$\frac{\partial \text{loss}}{\partial b1} = \left( \frac{\partial \text{loss}}{\partial h1_{\text{net}}} \right) \cdot 1 = -3780$$

- ###### **For Bias $b2$ (of node h2, local gradient $\frac{\partial h2_{\text{net}}}{\partial b2} = 1$):**
$$\frac{\partial \text{loss}}{\partial b2} = \left( \frac{\partial \text{loss}}{\partial h2_{\text{net}}} \right) \cdot 1 = -4680$$

---

### Final Gradients Overview

| Parameter / Node | Local Derivative Formula | Local Value | Final Gradient ($\frac{\partial \text{loss}}{\partial \theta}$) |
| :--- | :--- | :--- | :--- |
| **Output Node (`out`)** | $\text{out} - t$ | $1955 - 2000 = -45$ | **$-45$** |
| **Node $h1_{\text{out}}$** | $W2_1$ | $3$ | **$-135$** |
| **Node $h2_{\text{out}}$** | $W2_2$ | $2$ | **$-90$** |
| **Node $h1_{\text{net}}$** | $2 \cdot h1_{\text{net}}$ | $2 \cdot 14 = 28$ | **$-3780$** |
| **Node $h2_{\text{net}}$** | $2 \cdot h2_{\text{net}}$ | $2 \cdot 26 = 52$ | **$-4680$** |
| **Weight $W2_1$** | $h1_{\text{out}}$ | $196$ | **$-8820$** |
| **Weight $W2_2$** | $h2_{\text{out}}$ | $676$ | **$-30420$** |
| **Bias $b3$** | $1$ | $1$ | **$-45$** |
| **Weight $W1_1$** | $x_1$ | $4$ | **$-15120$** |
| **Weight $W1_3$** | $x_2$ | $3$ | **$-11340$** |
| **Weight $W1_2$** | $x_1$ | $4$ | **$-18720$** |
| **Weight $W1_4$** | $x_2$ | $3$ | **$-14040$** |
| **Bias $b1$** | $1$ | $1$ | **$-3780$** |
| **Bias $b2$** | $1$ | $1$ | **$-4680$** |

---

#### Summary
##### $\longrightarrow$ By linking together simple multiplications (the Chain Rule), we successfully traced the final error of $-45$ all the way back through the nodes, weights, and biases.
##### $\longrightarrow$ The network uses these exact gradient values with an optimization algorithm (like Gradient Descent) to update all weights and biases simultaneously.