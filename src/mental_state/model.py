"""From-scratch multinomial logistic regression using softmax and batch
gradient descent on the cross-entropy loss.
"""

import numpy as np


class SoftmaxRegressionScratch:
    """Multiclass logistic regression using softmax and batch gradient
    descent on the cross-entropy loss.

    Attributes:
        learning_rate (float): step size for gradient descent.
        n_iter (int): number of training epochs.
        weights (np.ndarray): weight matrix, shape (n_features, n_classes).
        bias (np.ndarray): bias vector, shape (n_classes,).
        loss_history (list): cross-entropy loss at each training iteration.
    """

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        """
        Args:
            learning_rate (float): step size for gradient descent.
            n_iterations (int): number of training epochs.
        """
        self.learning_rate = learning_rate
        self.n_iter = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def _softmax(self, z: np.ndarray):
        """Row-wise softmax with the max-subtraction trick for numerical
        stability.

        Args:
            z (np.ndarray): linear output, shape (n_samples, n_classes)
        Returns:
            np.ndarray: probabilities, shape (n_samples, n_classes)
        """
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _one_hot(self, y, n_classes):
        """Convert integer labels to a one-hot matrix.

        Args:
            y (np.ndarray): labels, shape (n_samples,)
            n_classes (int): number of unique classes
        Returns:
            np.ndarray: one-hot matrix, shape (n_samples, n_classes)
        """
        one_hot_matrix = np.zeros((len(y), n_classes))
        one_hot_matrix[np.arange(len(y)), y] = 1
        return one_hot_matrix

    def fit(self, X, y):
        """Train by batch gradient descent on the cross-entropy loss.

        Args:
            X (np.ndarray): training features, shape (n_samples, n_features)
            y (np.ndarray): training labels, shape (n_samples,)
        """
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        self.weights = np.zeros((n_features, n_classes))
        self.bias = np.zeros((n_classes,))
        one_hot = self._one_hot(y, n_classes)

        for i in range(self.n_iter):
            z = X @ self.weights + self.bias
            probs = self._softmax(z)

            log_probs = np.log(probs.clip(min=1e-12))
            loss = -np.sum(one_hot * log_probs) / n_samples
            self.loss_history.append(loss)

            delta = probs - one_hot
            dw = (X.T @ delta) / n_samples
            db = np.mean(delta, axis=0)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            if i % 200 == 0:
                print(f"Iter {i}: loss = {loss:.4f}")

    def predict_proba(self, X):
        """Class probabilities for new data.

        Args:
            X (np.ndarray): features, shape (n_samples, n_features)
        Returns:
            np.ndarray: probabilities, shape (n_samples, n_classes)
        """
        z = X @ self.weights + self.bias
        return self._softmax(z)

    def predict(self, X):
        """Predicted class labels (argmax of predict_proba).

        Args:
            X (np.ndarray): features, shape (n_samples, n_features)
        Returns:
            np.ndarray: predicted labels, shape (n_samples,)
        """
        return np.argmax(self.predict_proba(X), axis=1)
