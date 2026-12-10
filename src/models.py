import numpy as np
from src.metrics import sigmoid, binary_cross_entropy, regularized_objective, classification_error

# logistic regression

def logreg_logits(X, w, b):
    return X @ w + b

def logreg_prob(X, w, b):
    return sigmoid(logreg_logits(X, w, b))

def logreg_predict(X, w, b):
    prob = logreg_prob(X, w, b)
    return (prob >= 0.5).astype(np.int64)

def logreg_gradient(X, y, w, b, lmbda):
    n = X.shape[0]
    prob = logreg_prob(X, w, b)
    diff = prob - y
    grad_w = (X.T @ diff) / n + 2 * lmbda * w
    grad_b = float(np.mean(diff))
    return grad_w, grad_b

def train_logreg(X_train, y_train, X_val, y_val, lmbda, lr=0.1, num_updates=1000, log_every=10):
    d = X_train.shape[1]
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    finished = True

    history = {
        "step" : [],
        "train_objective" : [],
        "train_bce" : [],
        "val_bce" : [],
        "train_error" : [],
        "val_error" : [],
    }

    for i in range(num_updates + 1):
        if i % log_every == 0:
            z_tr = logreg_logits(X_train, w, b)
            z_val = logreg_logits(X_val, w, b)
            obj_tr = regularized_objective(z_tr, y_train, [w], lmbda)
            bce_tr = binary_cross_entropy(z_tr, y_train)
            bce_val = binary_cross_entropy(z_val, y_val)

            if not (np.isfinite(obj_tr) and np.isfinite(bce_tr) and np.isfinite(bce_val)):
                finished = False
                break
            
            p_tr = sigmoid(z_tr)
            p_val = sigmoid(z_val)

            history["step"].append(i)
            history["train_objective"].append(obj_tr)
            history["train_bce"].append(bce_tr)
            history["val_bce"].append(bce_val)
            history["train_error"].append(classification_error(p_tr, y_train))
            history["val_error"].append(classification_error(p_val, y_val))

        if i == num_updates: break

        grad_w, grad_b = logreg_gradient(X_train, y_train, w, b, lmbda)

        if not (np.all(np.isfinite(grad_w)) and np.isfinite(grad_b)):
            finished = False
            break

        w = w - lr * grad_w
        b = b - lr * grad_b

    return {
        "w" : w,
        "b" : b,
        "lmbda" : lmbda,
        "finished" : finished,
        "history" : history
    }

# feed forward neural network

def init_nn_params(d, h, seed):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(h, d))
    b1 = np.zeros(h, dtype=np.float64)
    W2 = rng.normal(0.0, np.sqrt(1.0 / h), size=(1, h))
    b2 = np.zeros(1, dtype=np.float64)
    return W1, b1, W2, b2

def nn_logits(X, W1, b1, W2, b2):
    Z1 = X @ W1.T + b1
    A1 = np.maximum(0.0, Z1)
    Z2 = A1 @ W2.T + b2

    if X.ndim == 1: return float(Z2[0])
    
    return Z2.reshape(-1)

def nn_prob(X, W1, b1, W2, b2):
    return sigmoid(nn_logits(X, W1, b1, W2, b2))

def nn_predict(X, W1, b1, W2, b2):
    prob = nn_prob(X, W1, b1, W2, b2)
    return (prob >= 0.5).astype(np.int64)

def nn_gradients(X, y, W1, b1, W2, b2, lmbda):
    Z1 = X @ W1.T + b1
    A1 = np.maximum(0.0, Z1)
    z2 = (A1 @ W2.T + b2).reshape(-1)
    prob = sigmoid(z2)
    n = X.shape[0]
    delta2 = (prob - y).reshape(-1, 1)
    grad_W2 = (delta2.T @ A1) / n + 2 * lmbda * W2
    grad_b2 = np.mean(delta2, axis=0)
    delta1 = (delta2 @ W2) * (Z1 > 0).astype(np.float64)
    grad_W1 = (delta1.T @ X) / n + 2 * lmbda * W1
    grad_b1 = np.mean(delta1, axis=0)
    return grad_W1, grad_b1, grad_W2, grad_b2

def train_nn(X_train, y_train, X_val, y_val, h, lmbda, seed, lr=0.05, num_updates=1000, log_every=10):
    W1, b1, W2, b2 = init_nn_params(X_train.shape[1], h, seed)
    finished = True

    history = {
        "step" : [],
        "train_objective" : [],
        "train_bce" : [],
        "val_bce" : [],
        "train_error" : [],
        "val_error" : [],
    }

    for i in range(num_updates + 1):
        if i % log_every == 0:
            z_tr = nn_logits(X_train, W1, b1, W2, b2)
            z_val = nn_logits(X_val, W1, b1, W2, b2)
            obj_tr = regularized_objective(z_tr, y_train, [W1, W2], lmbda)
            bce_tr = binary_cross_entropy(z_tr, y_train)
            bce_val = binary_cross_entropy(z_val, y_val)

            if not (np.isfinite(obj_tr) and np.isfinite(bce_tr) and np.isfinite(bce_val)):
                finished = False
                break
            
            p_tr = sigmoid(z_tr)
            p_val = sigmoid(z_val)

            history["step"].append(i)
            history["train_objective"].append(obj_tr)
            history["train_bce"].append(bce_tr)
            history["val_bce"].append(bce_val)
            history["train_error"].append(classification_error(p_tr, y_train))
            history["val_error"].append(classification_error(p_val, y_val))

        if i == num_updates: break

        grad_W1, grad_b1, grad_W2, grad_b2 = nn_gradients(X_train, y_train, W1, b1, W2, b2, lmbda)

        if not (np.all(np.isfinite(grad_W1)) and np.all(np.isfinite(grad_b1)) and np.all(np.isfinite(grad_W2)) and np.all(np.isfinite(grad_b2))):
            finished = False
            break

        W1 = W1 - lr * grad_W1
        b1 = b1 - lr * grad_b1
        W2 = W2 - lr * grad_W2
        b2 = b2 - lr * grad_b2

    return {
        "W1" : W1,
        "b1" : b1,
        "W2" : W2,
        "b2" : b2,
        "lmbda" : lmbda,
        "h" : h,
        "seed" : seed,
        "finished" : finished,
        "history" : history
    }