from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from mnist_data_utils import load_mnist_data
from sklearn.metrics import accuracy_score
import numpy as np
import os


if __name__ == "__main__":
    X, y = load_mnist_data()
    X = X / 255.0

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = MLPClassifier(hidden_layer_sizes=(20, 15), max_iter=20, alpha=1e-3,
                    solver='sgd', verbose=10, random_state=1, learning_rate_init=.1)
    model.fit(X_train, y_train)

    # Evalute
    y_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_pred)
    print(f"Training Accuracy: {train_accuracy}")

    y_predict = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_predict)
    print(f"Test Accuracy: {test_accuracy}")