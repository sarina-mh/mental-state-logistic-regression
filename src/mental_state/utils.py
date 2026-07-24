"""Utility functions for data preprocessing."""

import numpy as np
import pandas as pd


def train_val_split(X, y, val_size=0.2, random_state=42):
    """Stratified train/validation split, implemented without sklearn.

    Creates an 80/20 split that preserves class proportions across both
    partitions. Uses a single RNG instance for reproducibility.

    Args:
        X (pd.DataFrame): feature matrix.
        y (pd.Series): target labels.
        val_size (float): fraction of data to reserve for validation.
        random_state (int): seed for the random number generator.

    Returns:
        tuple: (X_train, X_val, y_train, y_val)
    """
    rng = np.random.default_rng(random_state)
    train_idx, val_idx = [], []

    for class_label in y.unique():
        class_indices = y[y == class_label].index.tolist()
        rng.shuffle(class_indices)
        split = int(len(class_indices) * (1 - val_size))
        train_idx.extend(class_indices[:split])
        val_idx.extend(class_indices[split:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    X_train = X.loc[train_idx].reset_index(drop=True)
    X_val = X.loc[val_idx].reset_index(drop=True)
    y_train = y.loc[train_idx].reset_index(drop=True)
    y_val = y.loc[val_idx].reset_index(drop=True)
    return X_train, X_val, y_train, y_val
