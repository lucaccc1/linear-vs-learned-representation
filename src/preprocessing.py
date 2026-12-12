import numpy as np

def fit_standardizer(X_train):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0, ddof=0)
    std = np.where(std == 0, 1, std)
    return mean, std

def apply_standardizer(X, mean, std):
    return (X - mean) / std

def map_features(X, dataset):
    x1 = X[:, 0]
    x2 = X[:, 1]
    if dataset == "xor":
        x3 = x1 * x2
    elif dataset == "circles":
        x3 = x1**2 + x2**2
    else:
        raise ValueError("unknown dataset")
    
    return np.column_stack((x1, x2, x3))