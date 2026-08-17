import pandas as pd
import numpy as np
import pickle
from MultiClassfier import MultiClassfier
from mnist_data_utils import download_mnist_dataset, load_mnist_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import argparse
import pickle



def train_model(X_train, y_train):
    model = MultiClassfier(X_train.shape[0], input_dim=X_train.shape[1], h1=20, h2=15, learning_rate=0.01, epochs=args.epochs)
    model.fit(X_train, y_train)
    return model


def main(args):
    if args.download:
        download_mnist_dataset()
    X, y = load_mnist_data()
    X = X / 255.0  
    encoder = OneHotEncoder(sparse_output=False)
    y_onehot = encoder.fit_transform(y.reshape(-1, 1))


    X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)

    # Training
    model = train_model(X_train, y_train)

    print("-" * 10 + "Training Results" + "-" * 10)
    # Evaluation with train set
    accuracy, _ = model.evaluate(X_train, y_train, True)
    print("\tTrain Accuracy: ", format(accuracy, ".2f"))

    # Evaluation with test set
    accuracy, _ = model.evaluate(X_test, y_test, True)
    print("\tTest Accuracy: ", format(accuracy, ".2f"))

    if args.save_model:
        with open('model.pickle', 'wb') as file:
            pickle.dump(model, file)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--download", type=int, default=0, help="Download MNIST dataset")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs to train")
    parser.add_argument("--save_model", type=int, default=1, help="Save the trained model if 1")

    args = parser.parse_args()

    main(args)