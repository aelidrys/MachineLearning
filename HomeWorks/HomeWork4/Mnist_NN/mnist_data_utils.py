import numpy as np 
import pandas as pd 
from sklearn.datasets import fetch_openml


def download_mnist_dataset():
    mnist = fetch_openml("mnist_784")
    X, y = mnist["data"].to_numpy(), mnist["target"].astype(int).to_numpy()

    # random_indices = np.random.choice(X.shape[0], size=5000, replace=True)
    # X = X[random_indices]
    # y = y[random_indices]
    np.save("./data/x.npy", X)
    np.save("./data/y.npy", y)

def load_mnist_data():
    X = np.load("./data/x.npy")
    y = np.load("./data/y.npy")
    return X, y

# if __name__ == "__main__":
#     download_mnist_dataset()