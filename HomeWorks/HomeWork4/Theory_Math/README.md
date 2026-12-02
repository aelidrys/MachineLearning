# Theory and Math verifications

### Problem 1: Softmax Input Shifting
### $Softmax(X - C) = \frac{e^{X_i-C}}{\sum_{j=1}^{N} e^{x_j-C}} = \frac{e^X_i  \frac{1}{e^{C}}}{\frac{1}{e^{C}} \sum_{j=1}^{N} e^{X_j}}$ 
### $Softmax(X - C) = \frac{e^{X_i}}{\sum_{j=1}^{N} e^{x_j}}$

---

### Problem 2: Softmax vs Sigmoid

### $Softmax(z_0, z_1)_1 = \frac{e^{z_1}}{e^{z_0}+e^{z_1}} = \frac{e^{z_1} \frac{1}{e^{z_1}}}{(e^{z_0}+e^{z_1}) \frac{1}{e^{z_1}}}$

### $Softmax(z_0, z_1)_1 = \frac{e^{z_1-z_1}}{e^{z_0-z_1}+e^{z_1-z_1}} = \frac{e^{0}}{e^{-(z1-z_0)}+e^{0}}$

### $Softmax(z_0, z_1)_1 = \frac{1}{1+e^{-(z_1-z_0)}} = \sigma(z_1-z_0)$

---

### Problem 3: Softmax Derivative

#### part 1 diagonal $\frac{\partial S(x_i)}{\partial x_i}$.

### $\frac{\partial S(x_1)}{\partial x_1} = \frac{e^{x_1}(e^{x_1}+e^{x_2}+e^{x_3})-e^{x_1}(e^{x_1})}{(e^{x_1}+e^{x_2}+e^{x_3})^2} = \frac{e^{2x_1}+e^{x_1}(e^{x_2}+e^{x_3})-e^{2x_1}}{(e^{x_1}+e^{x_2}+e^{x_3})^2}$

### $\frac{\partial S(x_1)}{\partial x_1} = \frac{e^{x_1}(e^{x_2}+e^{x_3})}{(e^{x_1}+e^{x_2}+e^{x_3})^2} = \frac{e^{x_1}}{(e^{x_1}+e^{x_2}+e^{x_3})} \frac{e^{x_2}+e^{x_3}}{(e^{x_1}+e^{x_2}+e^{x_3})} = S(x_1) \frac{e^{x_2}+e^{x_3}}{e^{x_1}+e^{x_2}+e^{x_3}}$

### $\frac{\partial S(x_1)}{\partial x_1} = S(x_1) \frac{e^{x_2}+e^{x_3}+e^{x_1}-e^{x_1}}{e^{x_1}+e^{x_2}+e^{x_3}} = S(x_1) (\frac{e^{x_2}+e^{x_3}+e^{x_1}}{e^{x_1}+e^{x_2}+e^{x_3}} - \frac{e^{x_1}}{e^{x_1}+e^{x_2}+e^{x_3}}) = S(x_1)(1-S(x_1))$

#### part 2 $\frac{\partial S(x_i)}{\partial x_j}$

### $\frac{\partial S(x_1)}{\partial x_2} = \frac{0-e^{x_1}(e^{x_2})}{(e^{x_1}+e^{x_2}+e^{x_3})^2} = -\frac{e^{x_1}}{e^{x_1}+e^{x_2}+e^{x_3}}  \frac{e^{x_2}}{e^{x_1}+e^{x_2}+e^{x_3}} = -s(x_1)S(x_2)$

### Problem 4: Softmax Derivative Implementation