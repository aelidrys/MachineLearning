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
##### $\longrightarrow$ We do this by walking backward through the network, from the final output back to the starting weights. At each step, we use the **Chain Rule**.

##### $\longrightarrow$ The Chain Rule simply says:
##### **Total Blame = (Blame from the step ahead) × (How much this specific step changed things)**
##### $\longrightarrow$ Or in math terms:
##### **Final Gradient = (Upstream Gradient) × (Local Gradient)**

##### $\longrightarrow$ Let's break this down into two phases: first finding the errors for the **nodes** (outputs and nets), and then finding the errors for the **weights**.

---

#### Phase 1: Node Gradients (Errors for Outputs and Nets)

<img src="imgs/backword1.png" width=800>

### Step 1: The Final Error (The Upstream Gradient)
##### $\longrightarrow$ First, we need to know how wrong our final prediction was.

- ###### **The Network's Guess (`out`):** 2049
- ###### **The True Answer (`t`):** 2020

##### $\longrightarrow$ The math for the error's derivative (the gradient) is simply the guess minus the true answer:
$$\frac{\partial \text{loss}}{\partial \text{out}} = \text{out} - t$$
$$\frac{\partial \text{loss}}{\partial \text{out}} = 2049 - 2020 = 29$$

##### $\longrightarrow$ This **29** is our starting "blame." We will pass this number backward to the rest of the network.


### Step 2: Going Back to the Hidden Layer Outputs ($h1_{\text{out}}$ and $h2_{\text{out}}$)
##### $\longrightarrow$ Now we ask: *How much did the outputs of the hidden nodes ($h1$ and $h2$) contribute to that final error?*

##### $\longrightarrow$ To find out, we multiply the error from Step 1 by the weights connecting them to the end (W2).

- ###### **For Node h1:**
##### $\longrightarrow$ The weight connecting $h1$ to the output is 3. We multiply our upstream blame (29) by this local weight (3).
$$\frac{\partial \text{loss}}{\partial h1_{\text{out}}} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial h1_{\text{out}}} \right)$$
$$\frac{\partial \text{loss}}{\partial h1_{\text{out}}} = 29 \cdot 3 = 87$$

- ###### **For Node h2:**
##### $\longrightarrow$ The weight connecting $h2$ to the output is 2.
$$\frac{\partial \text{loss}}{\partial h2_{\text{out}}} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial h2_{\text{out}}} \right)$$
$$\frac{\partial \text{loss}}{\partial h2_{\text{out}}} = 29 \cdot 2 = 58$$


### Step 3: Going Back Through the Activation Function
##### $\longrightarrow$ Before a node outputs a number, it passes it through an "activation function". In this image, the rule is to square the number (e.g., $14 \times 14 = 196$).
##### $\longrightarrow$ The rule for the derivative of a squared number is $2 \times \text{the original number}$. Let's pass the blame backward through this function!

- ###### **For Node h1:**
##### $\longrightarrow$ The original number inside $h1$ was 14. So the local gradient is $2 \cdot 14 = 28$. We multiply this by the blame we calculated for $h1$ in Step 2.
$$\frac{\partial \text{loss}}{\partial h1_{\text{net}}} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial h1_{\text{out}}} \right) \cdot \left( \frac{\partial h1_{\text{out}}}{\partial h1_{\text{net}}} \right)$$
$$\frac{\partial \text{loss}}{\partial h1_{\text{net}}} = 29 \cdot 3 \cdot (2 \cdot 14)$$
$$\frac{\partial \text{loss}}{\partial h1_{\text{net}}} = 29 \cdot 3 \cdot 28 = 2436$$

- ###### **For Node h2:**
##### $\longrightarrow$ The original number inside $h2$ was 27. So the local gradient is $2 \cdot 27 = 54$.
$$\frac{\partial \text{loss}}{\partial h2_{\text{net}}} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial h2_{\text{out}}} \right) \cdot \left( \frac{\partial h2_{\text{out}}}{\partial h2_{\text{net}}} \right)$$
$$\frac{\partial \text{loss}}{\partial h2_{\text{net}}} = 29 \cdot 2 \cdot (2 \cdot 27)$$
$$\frac{\partial \text{loss}}{\partial h2_{\text{net}}} = 29 \cdot 2 \cdot 54 = 3132$$

---

#### Phase 2: Weight Gradients (Errors for W2 and W1)
##### $\longrightarrow$ Now that we know the "blame" for every node in the network, we can finally calculate how much we need to adjust the weights.

<img src="imgs/backword2.png" width=800>

### Step 4: Going Back to the Output Weights (W2)
##### $\longrightarrow$ To find out how much the weights connecting to the output (`W2`) are to blame, we take the upstream error from the output node (29) and multiply it by the local gradient.
##### $\longrightarrow$ The local gradient for `W2` is simply the value that came out of the hidden node (`h_out`).

- ###### **For the Top W2 Weight (value = 3):**
##### $\longrightarrow$ The output from $h1$ was 196.
$$\frac{\partial \text{loss}}{\partial W2_{\text{top}}} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial W2_{\text{top}}} \right)$$
$$\frac{\partial \text{loss}}{\partial W2_{\text{top}}} = 29 \cdot 196 = 5684$$

- ###### **For the Bottom W2 Weight (value = 2):**
##### $\longrightarrow$ The output from $h2$ was 729.
$$\frac{\partial \text{loss}}{\partial W2_{\text{bottom}}} = \left( \frac{\partial \text{loss}}{\partial \text{out}} \right) \cdot \left( \frac{\partial \text{out}}{\partial W2_{\text{bottom}}} \right)$$
$$\frac{\partial \text{loss}}{\partial W2_{\text{bottom}}} = 29 \cdot 729 = 21141$$


### Step 5: Going Back to the First Weights (W1)
##### $\longrightarrow$ Finally, we calculate the blame for the very first weights (`W1`). We use the blame from the nodes they connect to ($h1_{\text{net}} = 2436$ and $h2_{\text{net}} = 3132$) and multiply by the input data ($X$).
##### $\longrightarrow$ *Note: As shown in the image, the inputs (4 and 3) are grouped into a simplified total input $X = 7$ for the gradient calculation.*

- ###### **The Weights connected to Node h1:**
##### $\longrightarrow$ We use $h1$'s blame from Step 3, which is **2436**.
$$\frac{\partial \text{loss}}{\partial W1\_1} = \left( \frac{\partial \text{loss}}{\partial h1_{\text{net}}} \right) \cdot \left( \frac{\partial h1_{\text{net}}}{\partial W1\_1} \right)$$
$$\frac{\partial \text{loss}}{\partial W1\_1} = (2436) \cdot 7 = 17052$$

- ###### **The Weights connected to Node h2:**
##### $\longrightarrow$ We use $h2$'s blame from Step 3, which is **3132**.
$$\frac{\partial \text{loss}}{\partial W1\_2} = \left( \frac{\partial \text{loss}}{\partial h2_{\text{net}}} \right) \cdot \left( \frac{\partial h2_{\text{net}}}{\partial W1\_2} \right)$$
$$\frac{\partial \text{loss}}{\partial W1\_2} = (3132) \cdot 7 = 21924$$

---

#### Summary
##### $\longrightarrow$ By linking together simple multiplications (the Chain Rule), we successfully traced the final error of 29 all the way back through the nodes and finally to the weights.
##### $\longrightarrow$ The network will now use these final large numbers to adjust its weights and become more accurate in the next round!
---

## Content
- [x] **introduction to Neural Netwirk**
- [x] **Neural Network structer**
- [x] **feed forword**
- [x] **Backpropagation**