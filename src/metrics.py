import numpy as np

def sigmoid(z):
    exp_neg = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + exp_neg), exp_neg / (1 + exp_neg))

def binary_cross_entropy(z, y):
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)

    max_z = np.maximum(0, z)
    log = np.log1p(np.exp(-np.abs(z)))

    return float(np.mean(max_z - y * z + log))

def regularized_objective(z, y, weights, lmbda):
    bce = binary_cross_entropy(z, y)

    l2_weights = 0
    for w in weights:
        l2_weights += np.sum(w**2)
        
    return float(bce + lmbda * l2_weights) # senza parametri da richiesta nella consegna

def classification_error(probs, y):
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.int64).reshape(-1)

    y_pred = (probs >= 0.5).astype(np.int64)

    return float(np.mean(y != y_pred))
