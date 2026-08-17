import numpy as np
import pandas as pd
from numpy.linalg import norm
from sklearn.metrics import accuracy_score


np.random.seed(0)

class MultiClassfier:
    def __init__(self, examples, input_dim=784, h1=20, h2=15, learning_rate=0.01, epochs=100):
        self.batch_size = 32
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.W1 = np.random.randn(input_dim, h1)
        self.b1 = np.zeros((1, h1))

        self.W2 = np.random.randn(h1, h2)
        self.b2 = np.zeros((1, h2))

        self.W3 = np.random.randn(h2, 10)
        self.b3 = np.zeros((1, 10))
        
    def tanh(self, x):
        return np.tanh(x)

    def forward(self, X, test=False):
        net1 = X.dot(self.W1) + self.b1
        out1 = self.tanh(net1)
        net2 = out1.dot(self.W2) + self.b2
        out2 = self.tanh(net2)
        net3 = out2.dot(self.W3) + self.b3
        out3 = self.softmax_batch(net3)
        # if test:
        #     print(f'out3_shape: {out3.shape}')
        return out1, out2, out3
    
    def dtanh(self, y):   # tanh derivative
        return 1 - y ** 2

    def backward(self, X, Y, out1, out2, out3):
        dE_dnet3 = out3 - Y
        dE_dout2 = dE_dnet3.dot(self.W3.T)
        dE_dnet2 = dE_dout2 * self.dtanh(out2)
        dE_dout1 = dE_dnet2.dot(self.W2.T)
        dE_dnet1 = dE_dout1 * self.dtanh(out1)

        dw3 = out2.T.dot(dE_dnet3)
        db3 = np.sum(dE_dnet3, axis=0, keepdims=True)
        dw2 = out1.T.dot(dE_dnet2)
        db2 = np.sum(dE_dnet2, axis=0, keepdims=True)
        dw1 = X.T.dot(dE_dnet1)
        db1 = np.sum(dE_dnet1, axis=0, keepdims=True)

        return dw1, db1, dw2, db2, dw3, db3
    
    def update_weights(self, dw1, db1, dw2, db2, dw3, db3):
        # update weights
        self.W1 -= dw1 * self.learning_rate
        self.b1 -= db1 * self.learning_rate
        self.W2 -= dw2 * self.learning_rate
        self.b2 -= db2 * self.learning_rate
        self.W3 -= dw3 * self.learning_rate
        self.b3 -= db3 * self.learning_rate
        
        
    def softmax_batch(self, X):
        exp_x = np.exp(X - np.max(X, axis=1, keepdims=True))
        s = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        return s
    
    def cross_entropy_batch(self, y_true, y_pred):
        loss = -np.sum(y_true * np.log(y_pred+1e-15)) / y_true.shape[0]
        return loss


    def continue_training(self, old_w1, old_b1, old_w2, old_b2, old_w3, old_b3):
        df_w1 = (norm(old_w1 - self.W1) > 1e-5)
        df_b1 = (norm(old_b1 - self.b1) > 1e-5)
        df_w2 = (norm(old_w2 - self.W2) > 1e-5)
        df_b2 = (norm(old_b2 - self.b2) > 1e-5)
        df_w3 = (norm(old_w3 - self.W3) > 1e-5)
        df_b3 = (norm(old_b3 - self.b3) > 1e-5)
        if df_w1 or df_b1 or df_w2 or df_b2 or df_w3 or df_b3:
            return True
        else:
            return False


    def fit(self, X_train, y_train):
        print('Starting training...')
        print(f'Number of training examples: {X_train.shape[0]}')
        old_w1 = self.W1 + 100
        old_b1 = self.b1 + 100
        old_w2 = self.W2 + 100
        old_b2 = self.b2 + 100
        old_w3 = self.W3 + 100
        old_b3 = self.b3 + 100

        epoch = 0
        while epoch < self.epochs and self.continue_training(old_w1, old_b1, old_w2, old_b2, old_w3, old_b3):

            for i in range(0, X_train.shape[0], self.batch_size):
                old_w1 = self.W1.copy()
                old_b1 = self.b1.copy()
                old_w2 = self.W2.copy()
                old_b2 = self.b2.copy()
                old_w3 = self.W3.copy()
                old_b3 = self.b3.copy()

                x_batch = X_train[i:i+self.batch_size]
                y_batch = y_train[i:i+self.batch_size]

                out1, out2, out3 = self.forward(x_batch)
                dw1, db1, dw2, db2, dw3, db3 = self.backward(x_batch, y_batch, out1, out2, out3)
                self.update_weights(dw1, db1, dw2, db2, dw3, db3)

            # Loss and Accuracy
            # accuracy, y_proba = self.evaluate(X_train, y_train)
            # loss = self.cross_entropy_batch(y_train, y_proba)
            print(f"epoch {epoch}")#, loss: {loss:.5f}, accuracy: {accuracy:.3f}")
            epoch += 1

    def predict_proba(self, X_test, test=False):
        out1, out2, out3 = self.forward(X_test, test=test)
        return out3

    def predict(self, X_test, test=False):
        out1, out2, out3 = self.forward(X_test, test=test)
        return np.argmax(out3, axis=1)

    def evaluate(self, X, y, test=False):
        y_propa = self.predict_proba(X, test=test)
        y_pred = np.argmax(y_propa, axis=1)
        y = np.argmax(y, axis=1)
        tp = np.sum([1 if y_pred[i] == y[i] else 0 for i in range(y.shape[0])])
        accuracy = tp / y.shape[0]
        
        if test:
            print(f"True Predictions: {tp}, Total: {y.shape[0]}")
            print(f"y_pred: {y_pred[:32]}")
            print(f"y_true: {y[:32]}")
        return accuracy, y_propa