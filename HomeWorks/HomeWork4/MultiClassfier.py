import numpy as np
import pandas as pd



class MultiClassfier:
    def __init__(self, X=None, Y=None, batch_size=32):
        self.batch_size = batch_size
        if X and Y:
            self.X = X
            self.Y = Y
            # self.w1 = np.random.randn(X.shape[1], 20) * 0.01
            # self.b1 = np.random.randn(1, 20) * 0.01
            # self.w2 = np.random.randn(20, 15) * 0.01
            # self.b2 = np.random.randn(1, 15) * 0.01
            # self.w3 = np.random.randn(15, Y.shape[0]) * 0.01
            # self.b3 = np.random.randn(1, Y.shape[0]) * 0.01
        
    def tanh(self, x):
        return np.tanh(x)

    def forward(self, X, W1, b1, W2, b2, W3, b3):
        net1 = X.dot(W1) + b1
        out1 = self.tanh(net1)
        net2 = out1.dot(W2) + b2
        out2 = self.tanh(net2)
        net3 = out2.dot(W3) + b3
        out3 = self.softmax_batch(net3)
        return net1, out1, net2, out2, net3, out3
    
    def dtanh(self, y):   # tanh derivative
        return 1 - y ** 2

    def backward(self, X, Y, W2, W3, out1, out2, out3):
        dE_dnet3 = out3 - Y
        dE_dout2 = dE_dnet3.dot(W3.T)
        dE_dnet2 = dE_dout2 * self.dtanh(out2)
        dE_dout1 = dE_dnet2.dot(W2.T)
        dE_dnet1 = dE_dout1 * self.dtanh(out1)
        
        dw3 = out2.T.dot(dE_dnet3)
        db3 = np.sum(dE_dnet3, axis=0, keepdims=True)
        dw2 = out1.T.dot(dE_dnet2)
        db2 = np.sum(dE_dnet2, axis=0, keepdims=True)
        dw1 = X.T.dot(dE_dnet1)
        db1 = np.sum(dE_dnet1, axis=0, keepdims=True)
        
        return dw1, db1, dw2, db2, dw3, db3, \
                dE_dnet3, dE_dout2, dE_dnet2, dE_dnet1
        
        
    def softmax_batch(self, X):
        X = X - np.max(X, axis=1, keepdims=True)
        s = np.exp(X) / np.sum(np.exp(X), axis=1, keepdims=True)
        return s
    
    def cross_entropy_batch(self, y_true, y_pred):
        loss = np.sum(-y_true * np.log(y_pred+1e-15)) / y_true.shape[0]
        print("loss:", loss)
        return loss

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)

    def evaluate(self, X_test, y_test):
        accuracy = self.model.score(X_test, y_test)
        return accuracy