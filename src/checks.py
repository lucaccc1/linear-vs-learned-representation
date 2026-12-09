import numpy as np
from pathlib import Path
from load_data import load_archive
from src.preprocessing import fit_standardizer, apply_standardizer

def check_data_and_preprocessing():
    datasets = ("linear", "xor", "circles")

    for data_name in datasets:
        path = Path("data") / f"{data_name}.npz"
        data = load_archive(path)
        
        X_train = data["X_train"]
        mean, std = fit_standardizer(X_train)
        X_train_std = apply_standardizer(X_train, mean, std)

        post_mean = np.mean(X_train_std, axis=0)
        post_std = np.std(X_train_std, axis=0, ddof=0)
        assert np.allclose(post_mean, 0.0, atol=1e-12)
        assert np.allclose(post_std, 1.0, atol=1e-12)

        #print(f"dataset: {data_name}")
        #print(f"pre mean: {mean}, std: {std}")
        #print(f"post mean: {post_mean}, std: {post_std}")
        #print("-" * 60)

if __name__ == "__main__":
    check_data_and_preprocessing()