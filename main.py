import json
import time
from pathlib import Path
import numpy as np
from sklearn.svm import SVC
from load_data import load_archive
from src.preprocessing import fit_standardizer, apply_standardizer, map_features
from src.metrics import classification_error
from src.models import train_logreg, train_nn

Path("results").mkdir(parents=True, exist_ok=True)
dataset = ("linear", "xor", "circles")
results_a = {}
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

    best_svm = None

    for c in svm_candidates:
        if best_svm is None:
            best_svm = c
        elif c["final_val_error"] < best_svm["final_val_error"]:
            best_svm = c
        elif c["final_val_error"] == best_svm["final_val_error"]:
            if c["C"] < best_svm["C"]:
                best_svm = c
    
    print(f"[{d}]")
    for c in logreg_candidates:
        print(f"  logreg | lambda={c['lmbda']} | train_err={c['final_train_error']:.4f} | val_err={c['final_val_error']:.4f} | val_bce={c['final_val_bce']:.4f}")
    print(f"  -> selected logreg: lambda={best_logreg['lmbda']} (val_err={best_logreg['final_val_error']:.4f})")

    for c in nn_candidates:
        print(f"  nn | h={c['h']}, lambda={c['lmbda']} | train_err={c['mean_train_error']:.4f} | val_err={c['mean_val_error']:.4f} +- {c['std_val_error']:.4f}")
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
        print(f"  logreg_phi | lambda={c['lmbda']} | train_err={c['final_train_error']:.4f} | val_err={c['final_val_error']:.4f} | val_bce={c['final_val_bce']:.4f}")
    print(f"  -> selected logreg_phi: lambda={best_logreg_phi['lmbda']} (val_err={best_logreg_phi['final_val_error']:.4f})\n")

    results_b[d] = {
        "scaler_mean": mean_phi.tolist(),
        "scaler_std": std_phi.tolist(),
        "logreg": {"candidates": logreg_phi_candidates, "selected": best_logreg_phi},
    }

with open(Path("results") / "experiment_b.json", "w", encoding="utf-8") as f:
    json.dump(results_b, f, indent=2)