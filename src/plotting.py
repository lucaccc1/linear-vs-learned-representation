import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from load_data import load_archive
from src.preprocessing import apply_standardizer, map_features
from src.metrics import sigmoid
from src.models import logreg_logits, nn_logits

plots_dir = Path("plots")
plots_dir.mkdir(parents=True, exist_ok=True)
dataset = ("linear", "xor", "circles")


def generate_all_plots():
    fig, axes = plt.subplots(3, 4, figsize=(16, 11))

    with open("results/experiment_a.json", "r", encoding="utf-8") as f:
        data_a = json.load(f)
    with open("results/experiment_b.json", "r", encoding="utf-8") as f:
        data_b = json.load(f)

    for row_idx, d in enumerate(dataset):
        raw_data = load_archive(Path("data") / f"{d}.npz")
        X_train = raw_data["X_train"]
        y_train = raw_data["y_train"]
        margin = 0.3
        x_min = X_train[:, 0].min() - margin
        x_max = X_train[:, 0].max() + margin
        y_min = X_train[:, 1].min() - margin
        y_max = X_train[:, 1].max() + margin
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
        grid_raw = np.column_stack((xx.ravel(), yy.ravel()))
        mean = np.array(data_a[d]["scaler_mean"])
        std = np.array(data_a[d]["scaler_std"])
        grid_std = apply_standardizer(grid_raw, mean, std)
        sel_lr = data_a[d]["logreg"]["selected"]
        w_lr = np.array(sel_lr["w"])
        b_lr = sel_lr["b"]
        pred_lr = (sigmoid(logreg_logits(grid_std, w_lr, b_lr)) >= 0.5).astype(int)
        sel_svm = data_a[d]["svm"]["selected"]
        w_svm = np.array(sel_svm["w"])
        b_svm = sel_svm["b"]
        pred_svm = (grid_std @ w_svm + b_svm >= 0.0).astype(int)
        sel_nn = data_a[d]["nn"]["selected"]
        run0 = sel_nn["runs"][0]
        W1 = np.array(run0["W1"])
        b1 = np.array(run0["b1"])
        W2 = np.array(run0["W2"])
        b2 = np.array(run0["b2"])
        pred_nn = (sigmoid(nn_logits(grid_std, W1, b1, W2, b2)) >= 0.5).astype(int)
        panels = [(pred_lr, f"LogReg (lambda={sel_lr['lmbda']})"),(pred_svm, f"Linear SVM (C={sel_svm['C']})"),(pred_nn, f"ReLU NN (h={sel_nn['h']}, lambda={sel_nn['lmbda']}, seed=0)")]

        if d == "xor" or d == "circles":
            grid_phi_raw = map_features(grid_raw, d)
            mean_phi = np.array(data_b[d]["scaler_mean"])
            std_phi = np.array(data_b[d]["scaler_std"])
            grid_phi_std = apply_standardizer(grid_phi_raw, mean_phi, std_phi)

            sel_lr_phi = data_b[d]["logreg"]["selected"]
            w_phi = np.array(sel_lr_phi["w"])
            b_phi = sel_lr_phi["b"]
            pred_lr_phi = (sigmoid(logreg_logits(grid_phi_std, w_phi, b_phi)) >= 0.5).astype(int)
            panels.append((pred_lr_phi, f"Mapped LogReg 3D (lambda={sel_lr_phi['lmbda']})"))
        else:
            axes[row_idx, 3].axis("off")

        for col_idx, (preds, title) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            Z = preds.reshape(xx.shape)
            ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], colors=["#3b82f6", "#ef4444"], alpha=0.22)

            if Z.min() < 0.5 and Z.max() > 0.5:
                ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=1.5)

            ax.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1], c="#2563eb", s=6, alpha=0.5, label="Class 0")
            ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], c="#dc2626", s=6, alpha=0.5, label="Class 1")

            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_title(title, fontsize=10)

            if col_idx == 0:
                ax.set_ylabel(f"{d}\n$x_2$")
            if row_idx == 2:
                ax.set_xlabel("$x_1$")
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="upper right", markerscale=2, fontsize=8)

    fig.tight_layout()
    fig.savefig(plots_dir / "decision_boundaries.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    
    xor_lr = data_a["xor"]["logreg"]["selected"]
    xor_nn = data_a["xor"]["nn"]["selected"]
    lr_hist = xor_lr["history"]
    nn_runs = xor_nn["runs"]

    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    panels2 = (
        (axes2[0, 0], "train_objective", "Regularized training objective", "Objective"),
        (axes2[0, 1], "val_bce", "Unregularized validation cross-entropy", "Validation BCE"),
        (axes2[1, 0], "train_error", "Training classification error", "Classification error"),
        (axes2[1, 1], "val_error", "Validation classification error", "Classification error"),
    )
    colors = ("#2563eb", "#16a34a", "#ea580c")

    for ax, key, title, ylabel in panels2:
        ax.plot(lr_hist["step"], lr_hist[key], "--", color="black", linewidth=2, label=f"LogReg (lambda={xor_lr['lmbda']})")

        for i in range(len(nn_runs)):
            h_nn = nn_runs[i]["history"]
            ax.plot(h_nn["step"], h_nn[key], color=colors[i], linewidth=1.5, label=f"ReLU NN seed {i}")

        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    axes2[1, 0].set_xlabel("Update step")
    axes2[1, 1].set_xlabel("Update step")
    axes2[0, 0].legend(fontsize=8.5, loc="upper right")

    fig2.tight_layout()
    fig2.savefig(plots_dir / "training_curves_xor.png", dpi=250, bbox_inches="tight")
    plt.close(fig2)

if __name__ == "__main__":
    generate_all_plots()