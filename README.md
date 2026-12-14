# linear-vs-learned-representation

## Reproduction command

```
Setup: `pip install -r requirements.txt`
Reproduce everything: `python main.py`
```

Run from the project root (where `main.py` is), with `data/` present
(contains `linear.npz`, `xor.npz`, `circles.npz`).

Optional preliminary check on the data archives:

```
python load_data.py
```

## Seeds

- NN: seeds `0, 1, 2` for every `(h, lambda)`, fixed explicitly in the loop in `main.py`
  and passed to `np.random.default_rng(seed)` in `init_nn_params`.
- Logistic regression and SVM: no seed (zero init / deterministic solver).
- Implementation checks (`src/checks.py`): seed 7 (random weights for the logistic-regression check and for the h=4 check network). They do not affect Experiments A, B, and C.

## Required Python packages

See `requirements.txt`:

- numpy
- matplotlib
- scikit-learn

Installed versions: `numpy==2.5.5`, `matplotlib==3.11.2`, `scikit-learn==1.9.1` (pinned in `requirements.txt`)

## Machine information

- OS: Fedora Linux 45 (Forty Five), 64-bit, kernel 7.3.8-300.fc45.x86_64
- Model: Micro-Star International Co., Ltd. Modern 14 C12M
- CPU: 12th Gen Intel Core i7-1255U x12
- RAM: 16.0 GiB
- GPU: Intel Iris Xe Graphics (ADL GT2)
- Python: 3.15.2

## Run time

- Full run (`python main.py`, Experiment A + B + C + plots), measured with `time python main.py`:
  ```
  real 0m41.455s 
  user 0m32.353s
  sys 0m12.126s
  ```
- Timings vary by about 10% between runs; all errors, losses and
  learned parameters are deterministic and identical across runs.
- Note: the `train_time_sec` values saved in the JSON files are the training time of each
  individual model (`time.perf_counter()` wrapped around the call to
  `train_logreg`/`train_nn`/`SVC.fit`) and include the periodic diagnostic evaluations
  (loss/error every `log_every` steps), not only the updates.

## Data files

- `data/linear.npz`
- `data/xor.npz`
- `data/circles.npz`

Each with splits `X_train, y_train, X_val, y_val, X_test, y_test` (6000/2000/1000 examples).

## Outputs and where to find them

- `results/experiment_a.json` — all candidates (logreg, NN per seed, SVM) for every dataset,
  with training curves and the final selection.
- `results/experiment_b.json` — logistic regression on mapped features (xor, circles).
- `results/experiment_c.json` — errors/BCE/times of the selected models on train/val/test.
- `plots/decision_boundaries.png` — 3x4 grid with the decision boundaries.
- `plots/training_curves_xor.png` — training curves (objective, val BCE, errors) on xor.
- `results/checks_section4_1_part1.txt`, `results/checks_section4_1_part2.txt`, `results/checks_section4_2.txt` — saved output of the implementation checks reported in Section 4 of the report (data/split checks, standardization checks, vectorized-vs-single-example and gradient-shape checks).