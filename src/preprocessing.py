import numpy as np

def fit_standardizer(X_train):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0, ddof=0)
    std = np.where(std == 0, 1, std)
    return mean, std

def apply_standardizer(X, mean, std):
    return (X - mean) / std