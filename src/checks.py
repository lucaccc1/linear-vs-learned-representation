import numpy as np
from pathlib import Path
from load_data import load_archive
from src.preprocessing import fit_standardizer, apply_standardizer
from src.models import *

def check_data_and_preprocessing():
    datasets = ("linear", "xor", "circles")

    for data_name in datasets:
        path = Path("data") / f"{data_name}.npz"
        data = load_archive(path)

        for split in ("train", "val", "test"):
            X_s, y_s = data[f"X_{split}"], data[f"y_{split}"]
            assert np.all(np.isfinite(X_s)), f"non finite values in {data_name} X_{split}"
            assert set(np.unique(y_s)).issubset({0, 1}), f"invalid labels in {data_name} y_{split}"

        X_train = data["X_train"]
        mean, std = fit_standardizer(X_train)
        X_train_std = apply_standardizer(X_train, mean, std)

        post_mean = np.mean(X_train_std, axis=0)
        post_std = np.std(X_train_std, axis=0, ddof=0)
        assert np.allclose(post_mean, 0.0, atol=1e-12)
        assert np.allclose(post_std, 1.0, atol=1e-12)

        print(f"dataset: {data_name}")
        print(f"  shapes: train={data['X_train'].shape}, val={data['X_val'].shape}, test={data['X_test'].shape} | finite=True | labels_ok=True")
        print(f"  pre mean: {mean}, std: {std}")
        print(f"  post mean: {post_mean}, std: {post_std}")
    
def check_models_and_gradients():
    path = Path("data") / "xor.npz"
    data = load_archive(path)
    mean, std = fit_standardizer(data["X_train"])
    X_val_std = apply_standardizer(data["X_val"], mean, std)
    X_sample = X_val_std[:10]
    y_sample = data["y_val"][:10]
    d = X_sample.shape[1]
    rng = np.random.default_rng(7)
    w = rng.normal(size=d)
    b = 0.25
    lr_prob_vec = logreg_prob(X_sample, w, b)
    lr_prob_single = []

    for i in X_sample:
        lr_prob_single.append(logreg_prob(i, w, b))
    lr_prob_single = np.array(lr_prob_single)

    lr_pred_vec = logreg_predict(X_sample, w, b)
    lr_pred_single = []

    for i in X_sample:
        lr_pred_single.append(logreg_predict(i, w, b))
    lr_pred_single = np.array(lr_pred_single)

    assert np.allclose(lr_prob_vec, lr_prob_single, atol=1e-12)
    assert np.array_equal(lr_pred_vec, lr_pred_single)

    grad_w, grad_b = logreg_gradient(X_sample, y_sample, w, b, lmbda=1e-2)
    assert grad_w.shape == w.shape and np.all(np.isfinite(grad_w))
    assert isinstance(grad_b, float) and np.isfinite(grad_b)
    print("logreg check ok")
    print(f"max prob diff: {np.max(np.abs(lr_prob_vec - lr_prob_single))}")
    print(f"grad_w shape: {grad_w.shape}, grad_b type: {type(grad_b).__name__}")

    h = 4
    W1, b1, W2, b2 = init_nn_params(d, h, seed=7)
    nn_prob_vec = nn_prob(X_sample, W1, b1, W2, b2)
    nn_prob_single = []

    for i in X_sample:
        nn_prob_single.append(nn_prob(i, W1, b1, W2, b2))

    nn_prob_single = np.array(nn_prob_single)
    nn_pred_vec = nn_predict(X_sample, W1, b1, W2, b2)
    nn_pred_single = []
    
    for i in X_sample:
        nn_pred_single.append(nn_predict(i, W1, b1, W2, b2))

    nn_pred_single = np.array(nn_pred_single)
    assert np.allclose(nn_prob_vec, nn_prob_single, atol=1e-12)
    assert np.array_equal(nn_pred_vec, nn_pred_single)
    grad_W1, grad_b1, grad_W2, grad_b2 = nn_gradients(X_sample, y_sample, W1, b1, W2, b2, lmbda=1e-2)
    assert grad_W1.shape == W1.shape and np.all(np.isfinite(grad_W1))
    assert grad_b1.shape == b1.shape and np.all(np.isfinite(grad_b1))
    assert grad_W2.shape == W2.shape and np.all(np.isfinite(grad_W2))
    assert grad_b2.shape == b2.shape and np.all(np.isfinite(grad_b2))
    print("nn check ok")
    print(f"max prob diff: {np.max(np.abs(nn_prob_vec - nn_prob_single))}")
    print(f"grad_W1: {grad_W1.shape}, grad_b1: {grad_b1.shape}, grad_W2: {grad_W2.shape}, grad_b2: {grad_b2.shape}")

if __name__ == "__main__":
    check_data_and_preprocessing()
    check_models_and_gradients()