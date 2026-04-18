"""
Post-hoc improvements on top of stack_final:
 1. per-category isotonic calibration (in CV)
 2. rank-space ridge blend
 3. combined blend of simplex + per-cat calibrated
"""

import os

import numpy as np
import pandas as pd
from datasets import load_dataset
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
SEED = 42
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")

VALID = {"Number Theory", "Geometry", "Combinatorics", "Algebra",
         "Inequalities", "Calculus"}


def clean_cat(raw):
    s = str(raw).split("\n")[0].strip()[:30]
    return s if s in VALID else "Other"


def sp(a, b): return float(spearmanr(a, b).correlation)


def main():
    stk = np.load(f"{CACHE_DIR}/stack_final.npz", allow_pickle=True)
    y = stk["y"].astype(np.float64)
    pred_best = stk["best_pred"].astype(np.float64)
    pred_sx = stk["simplex_pred"].astype(np.float64)
    print(f"  stack Ridge best:  Spearman {sp(y, pred_best):+.4f}")
    print(f"  stack simplex:     Spearman {sp(y, pred_sx):+.4f}")

    df = load_dataset(DATASET, split="train").to_pandas()
    cats = df["category"].fillna("Other").astype(str).apply(clean_cat).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # --- 1. Per-category isotonic calibration in CV ---
    print("\nPer-category isotonic calibration:")
    for name, p in [("Ridge", pred_best), ("simplex", pred_sx)]:
        calibrated = np.zeros_like(y)
        for tr, vl in kf.split(range(len(y))):
            for c in np.unique(cats):
                mtr = (cats[tr] == c)
                mvl = (cats[vl] == c)
                if mtr.sum() < 20 or mvl.sum() == 0:
                    # fall back: use global calibrator
                    ir = IsotonicRegression(out_of_bounds="clip")
                    ir.fit(p[tr], y[tr])
                    calibrated[np.array(vl)[mvl]] = ir.predict(p[np.array(vl)[mvl]])
                    continue
                ir = IsotonicRegression(out_of_bounds="clip")
                ir.fit(p[np.array(tr)[mtr]], y[np.array(tr)[mtr]])
                calibrated[np.array(vl)[mvl]] = ir.predict(p[np.array(vl)[mvl]])
        print(f"  {name:8s} calibrated  Spearman {sp(y, calibrated):+.4f}  "
              f"MAE {mean_absolute_error(y, calibrated):.3f}")

    # --- 2. Rank-space ridge blend ---
    print("\nRank-space ridge (convert each OOF to ranks, then fit Ridge):")
    keys = list(stk["simplex_keys"])
    # need the raw OOFs — stack_final saves simplex_keys but not the matrix.
    # Recompute matrix from cache.
    import importlib
    big = stk  # placeholder
    # Load all individual OOFs
    A_cols = []
    loaded_keys = []
    # Non-FT — rebuild quickly
    # Easier: use final_oof if present, else use the base models from stack_final
    # For speed, recompute A by reading the .npz files where possible.
    for k in keys:
        fn = None
        if k == "F1_deberta_L_s42_mse":  fn = "deberta_v3_large_oof.npz"
        elif k == "F2_deberta_L_s123_mse": fn = "deberta_v3_large_seed123.npz"
        elif k == "F5_deberta_L_s999_mse": fn = "deberta_v3_large_seed999.npz"
        elif k == "F7_deberta_L_rank_s42": fn = "deberta_v3_large_rank_s42.npz"
        elif k == "F3_deberta_B_s42_mse": fn = "deberta_v3_base_seed42.npz"
        elif k == "F6_deberta_B_s123_mse": fn = "deberta_v3_base_seed123.npz"
        elif k == "F4_mathberta_s42_mse": fn = "mathberta_seed42.npz"
        if fn and os.path.exists(f"{CACHE_DIR}/{fn}"):
            A_cols.append(np.load(f"{CACHE_DIR}/{fn}")["oof"].astype(np.float64))
            loaded_keys.append(k)
    if len(A_cols) >= 3:
        A = np.column_stack(A_cols)
        Ar = np.column_stack([(rankdata(c) - 1) / (len(c) - 1) for c in A_cols])
        yr = (rankdata(y) - 1) / (len(y) - 1)
        best_s = -1; best_a = None
        for a in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
            oof = np.zeros(len(y))
            for tr, vl in kf.split(range(len(y))):
                oof[vl] = Ridge(alpha=a).fit(Ar[tr], yr[tr]).predict(Ar[vl])
            s = sp(y, oof)
            if s > best_s:
                best_s = s; best_a = a
        print(f"  Ridge on ranks  best α={best_a}  Spearman {best_s:+.4f}  "
              f"(FT OOFs only, n={len(A_cols)})")


if __name__ == "__main__":
    main()
