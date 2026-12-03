# Logistic Regression: A Beginner-Friendly Tutorial

[⬅️ Back to Main ML Portfolio](../../README.md)

## Logistic Regression Prerequisites

- ##### [Linear Regression](../LinearRegression/README.md)
- ##### The natural logarithm (ln) and its derivative
- ##### The sigmoid and softmax functions, and their derivatives

## 1. Introduction

Logistic regression is built on top of linear regression. It uses the **same linear equation**, but it changes two things:

1. **The output** is passed through a function (sigmoid or softmax) so it becomes a probability.
2. **The loss function** is different, because the task is classification rather than predicting a number.

<div>
<img src="images/log_reg_map.png" width=700/>
</div>

To make the idea clear, this tutorial first lists what logistic regression keeps from linear regression, then what is different.

---

## 2. What Logistic Regression Reuses from Linear Regression

### The linear equation

With **one feature**, the equation is the familiar line:

```
y = m·x + b
```

With **many features** (for example, five), we simply expand it:

```
y = m1·x1 + m2·x2 + m3·x3 + m4·x4 + m5·x5 + b
```

In machine learning, the slopes `m` are usually called **weights** (`w`), and `b` is the **bias**. The general form is:

```
z = w1·x1 + w2·x2 + ... + wn·xn + b
```

Both linear regression and logistic regression start from this same equation. We call its result `z` in logistic regression, because it is only an intermediate value (see Section 4).

---

## 3. Differences Between Linear and Logistic Regression

### 3.1 Type of problem

| | Linear Regression | Logistic Regression |
|---|---|---|
| **Problem type** | Regression: predicting a continuous number (e.g., house price, temperature) | Classification: predicting a category (e.g., spam / not spam) |

> **Note:** Both models make "predictions". The real difference is the *type* of value predicted: a continuous number versus a class.

### 3.2 Type of output

**Linear regression:** the output can be any real number, from negative infinity to positive infinity. We cannot know its range in advance, whether the input comes from the training set or from new data.

**Logistic regression:** the output belongs to a **fixed, finite set of classes**.

- With 2 classes, the labels are 0 or 1.
- With 5 classes, there are exactly 5 possible labels (for example 0, 1, 2, 3, 4).
- With *n* classes, there are exactly *n* possible outputs. Each one represents a class.

> **Note:** Class labels are just names. Class "3" is not "bigger" than class "1". We could just as well call the classes "cat", "dog", "bird".

### 3.3 The task

- **Linear regression** looks for a line that **describes the data** (fits the trend).
<img src="images/lin_reg_ex.png" width=400>
- **Logistic regression** looks for a line (or, in higher dimensions, a plane) that **separates the data** into classes. This line is called the **decision boundary**.
<img src="images/log_reg_ex.png" width=400>

### 3.4 The loss function

| | Loss function |
|---|---|
| **Linear regression** | Mean Squared Error (MSE) |
| **Logistic regression** | Binary Cross-Entropy, also called Log Loss (for 2 classes) |

Cross-entropy is used because the model outputs probabilities. It strongly penalizes predictions that are confident but wrong.

---

## 4. How Logistic Regression Works

### Step 1: Compute the linear output

```
z = w1·x1 + w2·x2 + ... + wn·xn + b
```

This value `z` can be any real number, so it is not yet usable as a class. We need to convert it into a probability.

### Step 2: Convert `z` into a probability

#### Case A: Two classes (binary classification), use the sigmoid function

### $σ(z) = \frac{1}{1 + e^{-z}}$

The sigmoid squeezes any real number into the range **(0, 1)**:

- A very large positive `z` gives a value close to 1.
- A very large negative `z` gives a value close to 0.
- `z = 0` gives exactly 0.5.

The result is interpreted as the **probability that the sample belongs to class 1**:

```
P(class = 1) = σ(z)
```

#### Case B: More than two classes, use the softmax function

For *n* classes, the model computes one score `z_k` per class (each class has its own set of weights), then applies softmax:

### $\text{softmax}(z_k) = \frac{e^{z_k}}{e^{z_1} + e^{z_2} + \dots + e^{z_n}}$


Softmax gives **one probability per class**, and all the probabilities add up to 1.

### Step 3: Make the decision

#### Two classes: use a threshold

We choose a **threshold**, most commonly **0.5**:

- If `σ(z) >= 0.5` → predict **class 1**
- If `σ(z) < 0.5` → predict **class 0**

#### More than two classes: take the highest probability

We predict the class with the **largest probability** (the `argmax`).

> **Note:** The threshold of 0.5 is a default, not a rule. In some problems (for example, medical diagnosis) it makes sense to lower it so fewer positive cases are missed.

---

## 5. Quick Example

Suppose we predict whether a student passes (1) or fails (0), using study hours.

The model learned: `z = 1.2·hours − 4`

For a student who studied 5 hours:

```
z = 1.2 × 5 − 4 = 2
σ(2) = 1 / (1 + e^(-2)) ≈ 0.88
```

Since 0.88 ≥ 0.5, the model predicts **class 1 (pass)**.

For a student who studied 2 hours:

```
z = 1.2 × 2 − 4 = −1.6
σ(−1.6) ≈ 0.17
```

Since 0.17 < 0.5, the model predicts **class 0 (fail)**.

### Step 4: Calculate Loss, Compute Gradients, and Update Weights

After getting a probability, the model needs feedback on how far that probability is from the true label. We measure this with a **loss function** (also called cost or error).

#### Why use $-\ln(p)$?

Suppose the true class is `1`:
- If the predicted probability is close to `1` (say `p = 0.85`), the error should be **small**.
- If the predicted probability is close to `0` (say `p = 0.15`), the error should be **large**.

For probabilities between `0` and `1`, the natural logarithm $\ln(p)$ is negative, and it grows more negative as $p$ approaches `0`. Adding a minus sign turns it into a positive penalty:
- When $p = 0.85$: $-\ln(0.85) \approx 0.16$ (small loss)
- When $p = 0.15$: $-\ln(0.15) \approx 1.89$ (large loss)

#### Binary vs. General Cross-Entropy

For **two classes**, we want one formula that handles both cases (`y = 1` and `y = 0`):
- When `y = 1`, we penalize low `p` using $-\ln(p)$.
- When `y = 0`, a low `p` (like `0.1`) is actually *good*, so we penalize high `p` (a `p` close to `1`) using $-\ln(1 - p)$. For example, when `p = 0.1`, $-\ln(1 - 0.1) = -\ln(0.9) \approx 0.11$ (small loss).

Multiplying each term by `y` or `(1 - y)` acts like a switch so only the active class term applies:

$\mathcal{L}_{\text{BCE}} = -y \ln(p) - (1 - y) \ln(1 - p)$

More generally, with **one-hot encoded labels** across *n* classes (where the true class has `y = 1` and all other classes have `y = 0`), **Categorical Cross-Entropy** is:

$\mathcal{L}_{\text{CE}} = -\sum_{k=1}^{n} y_k \ln(p_k)$

#### Derivatives and Weight Updates (Gradient Descent)

With respect to $p$, the derivative of $-\ln(p)$ is:

$\frac{d}{dp}\bigl(-\ln(p)\bigr) = -\frac{1}{p}$

Using the chain rule across the full pipeline (linear score $z \to$ activation $p \to$ loss $\mathcal{L}$), the messy intermediate factors cancel out, giving a clean error signal with respect to $z$:

$\frac{\partial \mathcal{L}}{\partial z_k} = p_k - y_k$

*(Note: Deriving the softmax gradient for every class score involves the **Jacobian matrix**, which gets technical quickly. For a full walkthrough of the matrix and Jacobian math, see [GeeksforGeeks: Derivative of Softmax Function](https://www.geeksforgeeks.org/the-derivative-of-softmax-function-and-its-prototype-implementation/).)*

From $\frac{\partial \mathcal{L}}{\partial z}$, we get the gradients for the weights and bias and update them in the opposite direction of the gradient using a **learning rate** $\alpha$ (alpha):
$w = w - α * \frac{∂L}{∂w}$

$b = b - α * \frac{∂L}{∂b}$

#### Step 5: Repeat (Training Loop)

One pass through the training data—computing `z`, probabilities, loss, gradients, and updating `w` and `b`—is one step. Repeating this process over many passes (**epochs**) gradually lowers the loss and improves the decision boundary.


---

## 6. Summary

| | Linear Regression | Logistic Regression |
|---|---|---|
| **Equation** | `z = w·x + b` | `z = w·x + b` (same) |
| **Extra step** | None | Sigmoid (2 classes) or softmax (more classes) |
| **Problem type** | Regression | Classification |
| **Output** | Any real number | Probability, then a class |
| **Task** | Fit a line to the data | Find a boundary that separates the classes |
| **Loss function** | Mean Squared Error | Cross-Entropy (Log Loss) |

**Key idea:** logistic regression = linear equation + sigmoid/softmax + cross-entropy loss.

<img src="images/log_reg_conclusion.png" width=800 />
