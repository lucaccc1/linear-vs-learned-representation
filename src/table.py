import json
from pathlib import Path

results = json.load(open(Path("results") / "experiment_c.json"))
datasets = ("linear", "xor", "circles")
model_labels = {"logreg": "LogReg", "nn": "NN", "svm": "SVM (linear)", "logreg_phi": "LogReg + $\\phi(x)$"}
hyperparam_labels = {"logreg": "lmbda", "nn": "h", "svm": "C", "logreg_phi": "lmbda"}

def fmt_hyperparam(model, r):
    if model == "nn":
        return f"$h={r['h']}$, $\\lambda={r['lmbda']:g}$"
    elif model == "svm":
        return f"$C={r['C']:g}$"
    else:
        return f"$\\lambda={r['lmbda']:g}$"

def fmt_error(model, r, split):
    if model == "nn":
        mean = r[f"mean_{split}_error"]
        std = r[f"std_{split}_error"]
        return f"${mean:.3f} \\pm {std:.3f}$"
    else:
        return f"${r[f'{split}_error']:.3f}$"

def fmt_bce(model, r, split):
    if model == "svm":
        return "---"
    elif model == "nn":
        mean = r[f"mean_{split}_bce"]
        std = r[f"std_{split}_bce"]
        return f"${mean:.3f} \\pm {std:.3f}$"
    else:
        return f"${r[f'{split}_bce']:.3f}$"

def fmt_time(model, r):
    if model == "nn":
        mean = r["mean_train_time_sec"]
        std = r["std_train_time_sec"]
        return f"${mean:.3f} \\pm {std:.3f}$"
    else:
        return f"${r['train_time_sec']:.3f}$"

lines = []
lines.append("\\begin{table}[h]")
lines.append("\\centering")
lines.append("\\small")
lines.append("\\begin{tabular}{llcccccc}")
lines.append("\\toprule")
lines.append("Dataset & Model & Hyperparameters & Train err. & Val err. & Test err. & Test BCE & Train time (s) \\\\")
lines.append("\\midrule")

for d in datasets:
    models = ["logreg", "nn", "svm"]
    if "logreg_phi" in results[d]:
        models.append("logreg_phi")

    for i, model in enumerate(models):
        r = results[d][model]
        dataset_cell = d if i == 0 else ""
        row = (
            f"{dataset_cell} & {model_labels[model]} & {fmt_hyperparam(model, r)} & "
            f"{fmt_error(model, r, 'train')} & {fmt_error(model, r, 'val')} & {fmt_error(model, r, 'test')} & "
            f"{fmt_bce(model, r, 'test')} & {fmt_time(model, r)} \\\\"
        )
        lines.append(row)

    if d != datasets[-1]:
        lines.append("\\midrule")

lines.append("\\bottomrule")
lines.append("\\end{tabular}")
lines.append("\\caption{Selected hyperparameters and performance on train/val/test sets for each model and dataset. "
              "Errors are classification errors (0--1 loss); BCE is binary cross-entropy. "
              "NN results are mean $\\pm$ std over 3 seeds. SVM has no probabilistic output, hence no BCE.}")
lines.append("\\label{tab:results}")
lines.append("\\end{table}")
out_path = Path("results") / "table.tex"
out_path.write_text("\n".join(lines) + "\n")