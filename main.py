import json
import time
from pathlib import Path
import numpy as np
from sklearn.svm import SVC
from load_data import load_archive
from src.preprocessing import fit_standardizer, apply_standardizer, map_features
from src.metrics import classification_error, sigmoid, binary_cross_entropy
from src.models import train_logreg, train_nn, logreg_logits, nn_logits
from src.plotting import generate_all_plots
from src.table import generate_table
from src.checks import check_data_and_preprocessing, check_models_and_gradients

Path("results").mkdir(parents=True, exist_ok=True)
dataset = ("linear", "xor", "circles")
results_a = {}
selected_svm_models = {}
lmbdas = [0.0, 1e-3, 1e-2]

for d in dataset:
    data = load_archive(Path("data") / f"{d}.npz")
    mean, std = fit_standardizer(data["X_train"])
    X_train = apply_standardizer(data["X_train"], mean, std)
    y_train = data["y_train"]
    X_val = apply_standardizer(data["X_val"], mean, std)
    y_val = data["y_val"]
    logreg_candidates = []

    for l in lmbdas:
        t0 = time.perf_counter()
        res = train_logreg(X_train, y_train, X_val, y_val, lmbda=l, lr=0.1, num_updates=1000, log_every=10)
        elapsed = time.perf_counter() - t0
        res["w"] = res["w"].tolist()
        res["train_time_sec"] = elapsed

        if len(res["history"]["step"]) > 0:
            res["final_train_error"] = res["history"]["train_error"][-1]
            res["final_val_error"] = res["history"]["val_error"][-1]
            res["final_train_bce"] = res["history"]["train_bce"][-1]
            res["final_val_bce"] = res["history"]["val_bce"][-1]
        else:
            res["final_train_error"] = None
            res["final_val_error"] = None
            res["final_train_bce"] = None
            res["final_val_bce"] = None

        logreg_candidates.append(res)

    best_logreg = None

    for c in logreg_candidates:
        if not c["finished"]:
            continue

        if best_logreg is None:
            best_logreg = c
        elif c["final_val_error"] < best_logreg["final_val_error"]:
            best_logreg = c
        elif c["final_val_error"] == best_logreg["final_val_error"]:
            if c["lmbda"] > best_logreg["lmbda"]:
                best_logreg = c
    
    nn_candidates = []
    widths = [2, 16]
    nn_lmbdas = [0.0, 1e-3]
    seeds = [0, 1, 2]

    for h in widths:
        for l in nn_lmbdas:
            runs = []
            all_finished = True

            for s in seeds:
                t0 = time.perf_counter()
                res = train_nn(X_train, y_train, X_val, y_val, h=h, lmbda=l, seed=s, lr=0.05, num_updates=1000, log_every=10)
                elapsed = time.perf_counter() - t0

                res["W1"] = res["W1"].tolist()
                res["b1"] = res["b1"].tolist()
                res["W2"] = res["W2"].tolist()
                res["b2"] = res["b2"].tolist()
                res["train_time_sec"] = elapsed

                if len(res["history"]["step"]) > 0:
                    res["final_train_error"] = res["history"]["train_error"][-1]
                    res["final_val_error"] = res["history"]["val_error"][-1]
                    res["final_train_bce"] = res["history"]["train_bce"][-1]
                    res["final_val_bce"] = res["history"]["val_bce"][-1]
                else:
                    res["final_train_error"] = None
                    res["final_val_error"] = None
                    res["final_train_bce"] = None
                    res["final_val_bce"] = None

                if not res["finished"]:
                    all_finished = False

                runs.append(res)

            if all_finished:
                train_errors = [r["final_train_error"] for r in runs]
                val_errors = [r["final_val_error"] for r in runs]
                mean_train_error = float(np.mean(train_errors))
                std_train_error = float(np.std(train_errors, ddof=1))
                mean_val_error = float(np.mean(val_errors))
                std_val_error = float(np.std(val_errors, ddof=1))
            else:
                mean_train_error = None
                std_train_error = None
                mean_val_error = None
                std_val_error = None

            cand = {
                "h": h,
                "lmbda": l,
                "finished": all_finished,
                "mean_train_error": mean_train_error,
                "std_train_error": std_train_error,
                "mean_val_error": mean_val_error,
                "std_val_error": std_val_error,
                "runs": runs,
            }
            nn_candidates.append(cand)

    best_nn = None

    for c in nn_candidates:
        if not c["finished"]:
            continue

        if best_nn is None:
            best_nn = c
        elif c["mean_val_error"] < best_nn["mean_val_error"]:
            best_nn = c
        elif c["mean_val_error"] == best_nn["mean_val_error"]:
            if c["h"] < best_nn["h"]:
                best_nn = c
            elif c["h"] == best_nn["h"] and c["lmbda"] > best_nn["lmbda"]:
                best_nn = c

    svm_candidates = []
    fitted_svms = {}
    C = (0.1, 1.0, 10.0)

    for c in C:
        t0 = time.perf_counter()
        clf = SVC(kernel="linear", C=c)
        clf.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        train_err = classification_error(clf.predict(X_train), y_train)
        val_err = classification_error(clf.predict(X_val), y_val)
        cand = {
            "C": c,
            "train_time_sec": elapsed,
            "final_train_error": train_err,
            "final_val_error": val_err,
            "w": clf.coef_.reshape(-1).tolist(),
            "b": float(clf.intercept_[0]),
            "finished": True,
        }
        svm_candidates.append(cand)
        fitted_svms[c] = clf

    best_svm = None
    for c in svm_candidates:
        if best_svm is None:
            best_svm = c
        elif c["final_val_error"] < best_svm["final_val_error"]:
            best_svm = c
        elif c["final_val_error"] == best_svm["final_val_error"]:
            if c["C"] < best_svm["C"]:
                best_svm = c

    selected_svm_models[d] = fitted_svms[best_svm["C"]]

    print(f"[{d}]")
    for c in logreg_candidates:
        if c["finished"]:
            print(f"  logreg | lambda={c['lmbda']} | train_err={c['final_train_error']:.4f} | val_err={c['final_val_error']:.4f} | val_bce={c['final_val_bce']:.4f}")
        else:
            print(f"  logreg | lambda={c['lmbda']} | FAILED (nonfinite)")
    if best_logreg is None:
        print("  -> selected logreg: NONE (no model selected: all candidates produced nonfinite values)")
    else:
        print(f"  -> selected logreg: lambda={best_logreg['lmbda']} (val_err={best_logreg['final_val_error']:.4f})")

    for c in nn_candidates:
        if c["finished"]:
            print(f"  nn | h={c['h']}, lambda={c['lmbda']} | train_err={c['mean_train_error']:.4f} | val_err={c['mean_val_error']:.4f} +- {c['std_val_error']:.4f}")
        else:
            print(f"  nn | h={c['h']}, lambda={c['lmbda']} | FAILED (nonfinite)")
    if best_nn is None:
        print("  -> selected nn: NONE (no model selected: all candidates produced nonfinite values)")
    else:
        print(f"  -> selected nn: h={best_nn['h']}, lambda={best_nn['lmbda']} (val_err={best_nn['mean_val_error']:.4f} +- {best_nn['std_val_error']:.4f})")

    for c in svm_candidates:
        print(f"  svm | C={c['C']} | train_err={c['final_train_error']:.4f} | val_err={c['final_val_error']:.4f}")
    print(f"  -> selected svm: C={best_svm['C']} (val_err={best_svm['final_val_error']:.4f})\n")

    results_a[d] = {
        "scaler_mean": mean.tolist(),
        "scaler_std": std.tolist(),
        "logreg": {"candidates": logreg_candidates, "selected": best_logreg},
        "nn": {"candidates": nn_candidates, "selected": best_nn},
        "svm": {"candidates": svm_candidates, "selected": best_svm},
    }

with open(Path("results") / "experiment_a.json", "w", encoding="utf-8") as f:
    json.dump(results_a, f, indent=2)

results_b = {}

for d in ("xor", "circles"):
    data = load_archive(Path("data") / f"{d}.npz")
    X_train_phi_raw = map_features(data["X_train"], d)
    X_val_phi_raw = map_features(data["X_val"], d)
    mean_phi, std_phi = fit_standardizer(X_train_phi_raw)
    X_train_phi = apply_standardizer(X_train_phi_raw, mean_phi, std_phi)
    y_train = data["y_train"]
    X_val_phi = apply_standardizer(X_val_phi_raw, mean_phi, std_phi)
    y_val = data["y_val"]

    logreg_phi_candidates = []

    for l in lmbdas:
        t0 = time.perf_counter()
        res = train_logreg(X_train_phi, y_train, X_val_phi, y_val, lmbda=l, lr=0.1, num_updates=1000, log_every=10)
        elapsed = time.perf_counter() - t0
        res["w"] = res["w"].tolist()
        res["train_time_sec"] = elapsed

        if len(res["history"]["step"]) > 0:
            res["final_train_error"] = res["history"]["train_error"][-1]
            res["final_val_error"] = res["history"]["val_error"][-1]
            res["final_train_bce"] = res["history"]["train_bce"][-1]
            res["final_val_bce"] = res["history"]["val_bce"][-1]
        else:
            res["final_train_error"] = None
            res["final_val_error"] = None
            res["final_train_bce"] = None
            res["final_val_bce"] = None

        logreg_phi_candidates.append(res)

    best_logreg_phi = None

    for cand in logreg_phi_candidates:
        if not cand["finished"]:
            continue
        if best_logreg_phi is None:
            best_logreg_phi = cand
        elif cand["final_val_error"] < best_logreg_phi["final_val_error"]:
            best_logreg_phi = cand
        elif cand["final_val_error"] == best_logreg_phi["final_val_error"]:
            if cand["lmbda"] > best_logreg_phi["lmbda"]:
                best_logreg_phi = cand

    print(f"[{d} - mapped 3D]")
    for c in logreg_phi_candidates:
        if c["finished"]:
            print(f"  logreg_phi | lambda={c['lmbda']} | train_err={c['final_train_error']:.4f} | val_err={c['final_val_error']:.4f} | val_bce={c['final_val_bce']:.4f}")
        else:
            print(f"  logreg_phi | lambda={c['lmbda']} | FAILED (nonfinite)")
    if best_logreg_phi is None:
        print("  -> selected logreg_phi: NONE (no model selected: all candidates produced nonfinite values)\n")
    else:
        print(f"  -> selected logreg_phi: lambda={best_logreg_phi['lmbda']} (val_err={best_logreg_phi['final_val_error']:.4f})\n")

    results_b[d] = {
        "scaler_mean": mean_phi.tolist(),
        "scaler_std": std_phi.tolist(),
        "logreg": {"candidates": logreg_phi_candidates, "selected": best_logreg_phi},
    }

with open(Path("results") / "experiment_b.json", "w", encoding="utf-8") as f:
    json.dump(results_b, f, indent=2)

results_c = {}

for d in dataset:
    data = load_archive(Path("data") / f"{d}.npz")
    y_test = data["y_test"]
    mean = np.array(results_a[d]["scaler_mean"])
    std = np.array(results_a[d]["scaler_std"])
    X_test_std = apply_standardizer(data["X_test"], mean, std)
    sel_lr = results_a[d]["logreg"]["selected"]
    sel_nn = results_a[d]["nn"]["selected"]

    if sel_lr is None or sel_nn is None:
        raise RuntimeError(f"cannot run experiment C on '{d}': no valid model selected in experiment A")

    w = np.array(sel_lr["w"])
    b = sel_lr["b"]
    z_test = logreg_logits(X_test_std, w, b)
    p_test = sigmoid(z_test)
    lr_test_err = classification_error(p_test, y_test)
    lr_test_bce = binary_cross_entropy(z_test, y_test)
    sel_nn = results_a[d]["nn"]["selected"]
    nn_test_errs = []
    nn_test_bces = []
    nn_train_bces = []
    nn_val_bces = []
    nn_times = []

    for run in sel_nn["runs"]:
        W1 = np.array(run["W1"])
        b1 = np.array(run["b1"])
        W2 = np.array(run["W2"])
        b2 = np.array(run["b2"])
        z_test = nn_logits(X_test_std, W1, b1, W2, b2)
        p_test = sigmoid(z_test)
        nn_test_errs.append(classification_error(p_test, y_test))
        nn_test_bces.append(binary_cross_entropy(z_test, y_test))
        nn_train_bces.append(run["final_train_bce"])
        nn_val_bces.append(run["final_val_bce"])
        nn_times.append(run["train_time_sec"])

    nn_mean_test_err = float(np.mean(nn_test_errs))
    nn_std_test_err = float(np.std(nn_test_errs, ddof=1))
    nn_mean_test_bce = float(np.mean(nn_test_bces))
    nn_std_test_bce = float(np.std(nn_test_bces, ddof=1))
    sel_svm = results_a[d]["svm"]["selected"]
    svm_test_err = classification_error(selected_svm_models[d].predict(X_test_std), y_test)

    results_c[d] = {
        "logreg": {
            "lmbda": sel_lr["lmbda"],
            "train_error": sel_lr["final_train_error"],
            "val_error": sel_lr["final_val_error"],
            "test_error": lr_test_err,
            "train_bce": sel_lr["final_train_bce"],
            "val_bce": sel_lr["final_val_bce"],
            "test_bce": lr_test_bce,
            "train_time_sec": sel_lr["train_time_sec"],
        },
        "nn": {
            "h": sel_nn["h"],
            "lmbda": sel_nn["lmbda"],
            "mean_train_error": sel_nn["mean_train_error"],
            "std_train_error": sel_nn["std_train_error"],
            "mean_val_error": sel_nn["mean_val_error"],
            "std_val_error": sel_nn["std_val_error"],
            "mean_test_error": nn_mean_test_err,
            "std_test_error": nn_std_test_err,
            "mean_train_bce": float(np.mean(nn_train_bces)),
            "std_train_bce": float(np.std(nn_train_bces, ddof=1)),
            "mean_val_bce": float(np.mean(nn_val_bces)),
            "std_val_bce": float(np.std(nn_val_bces, ddof=1)),
            "mean_test_bce": nn_mean_test_bce,
            "std_test_bce": nn_std_test_bce,
            "mean_train_time_sec": float(np.mean(nn_times)),
            "std_train_time_sec": float(np.std(nn_times, ddof=1)),
        },
        "svm": {
            "C": sel_svm["C"],
            "train_error": sel_svm["final_train_error"],
            "val_error": sel_svm["final_val_error"],
            "test_error": svm_test_err,
            "train_bce": None,
            "val_bce": None,
            "test_bce": None,
            "train_time_sec": sel_svm["train_time_sec"],
        },
    }

    print(f"[TEST - {d}]")
    print(f"  logreg (lambda={sel_lr['lmbda']}) | test_err={lr_test_err:.4f} | test_bce={lr_test_bce:.4f}")
    print(f"  nn (h={sel_nn['h']}, lambda={sel_nn['lmbda']}) | test_err={nn_mean_test_err:.4f} +- {nn_std_test_err:.4f} | test_bce={nn_mean_test_bce:.4f} +- {nn_std_test_bce:.4f}")
    print(f"  svm (C={sel_svm['C']}) | test_err={svm_test_err:.4f}")

    if d == "xor" or d == "circles":
        X_test_phi_raw = map_features(data["X_test"], d)
        mean_phi = np.array(results_b[d]["scaler_mean"])
        std_phi = np.array(results_b[d]["scaler_std"])
        X_test_phi = apply_standardizer(X_test_phi_raw, mean_phi, std_phi)
        sel_lr_phi = results_b[d]["logreg"]["selected"]
        w_phi = np.array(sel_lr_phi["w"])
        b_phi = sel_lr_phi["b"]
        z_test_phi = logreg_logits(X_test_phi, w_phi, b_phi)
        p_test_phi = sigmoid(z_test_phi)
        lr_phi_test_err = classification_error(p_test_phi, y_test)
        lr_phi_test_bce = binary_cross_entropy(z_test_phi, y_test)

        results_c[d]["logreg_phi"] = {
            "lmbda": sel_lr_phi["lmbda"],
            "train_error": sel_lr_phi["final_train_error"],
            "val_error": sel_lr_phi["final_val_error"],
            "test_error": lr_phi_test_err,
            "train_bce": sel_lr_phi["final_train_bce"],
            "val_bce": sel_lr_phi["final_val_bce"],
            "test_bce": lr_phi_test_bce,
            "train_time_sec": sel_lr_phi["train_time_sec"],
        }
        print(f"  logreg_phi (lambda={sel_lr_phi['lmbda']}) | test_err={lr_phi_test_err:.4f} | test_bce={lr_phi_test_bce:.4f}")

    print()

with open(Path("results") / "experiment_c.json", "w", encoding="utf-8") as f:
    json.dump(results_c, f, indent=2)

check_data_and_preprocessing()
check_models_and_gradients()
generate_all_plots()
generate_table()