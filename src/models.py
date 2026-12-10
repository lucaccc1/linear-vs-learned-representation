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