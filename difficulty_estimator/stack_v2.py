"""
Full stack v2 — 5-fold Ridge meta-learner over every available base OOF:

Non-fine-tune learners (rebuilt from cached features):
  B6  TF-IDF(word+char) + Ridge
  M1  bge-large + Ridge
  M2  gte-large + Ridge
  M3  e5-large-v2 + Ridge
  M4  concat-3-emb + Ridge
  M5  concat-3-emb + XGBoost (GPU)
  M6  concat-3-emb + Ridge on rank(y)

Fine-tune learners (produced by finetune_v2.py / finetune_deberta.py):
  F1  deberta-v3-large seed=42      (best-internal-val checkpoint)
  F2  deberta-v3-large seed=123     (avg last-3 epochs)
  F3  deberta-v3-base   seed=42     (avg last-3 epochs)
  F4  mathberta         seed=42     (avg last-4 epochs)

Stacking options tried:
  - Raw Ridge stack
  - Ridge on rank-normalised columns (sometimes helps when scales differ)
  - Non-negative LS blend (stays interpretable)
  - Convex simplex blend via coordinate ascent on Spearman
"""

import os
import warnings

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.optimize import nnls
from scipy.sparse import hstack as sparse_hstack
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
SEED = 42
N_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def sp(a, b): return float(spearmanr(a, b).correlation)
def pr(a, b): return float(pearsonr(a, b)[0])


def cv_ridge(X, y, kf, alpha=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        oof[vl] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[vl])
    return oof


def cv_ridge_rank(X, y, kf, alpha=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        yr = (rankdata(y[tr], method="average") - 1) / (len(y[tr]) - 1)
        oof[vl] = Ridge(alpha=alpha).fit(X[tr], yr).predict(X[vl])
    return oof


def rank01(x):
    r = rankdata(x, method="average")
    return (r - 1) / (len(r) - 1)


def main():
    print(f"Device: {DEVICE}")
    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].astype(np.float32).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # ── 1. Rebuild non-FT OOFs ──
    print("\n[1] Non-fine-tune OOFs ...")
    E_bge = np.load(f"{CACHE_DIR}/emb__BAAI_bge-large-en-v1.5__orig.npy").astype(np.float32)
    E_gte = np.load(f"{CACHE_DIR}/emb__thenlper_gte-large__orig.npy").astype(np.float32)
    E_e5  = np.load(f"{CACHE_DIR}/emb__intfloat_e5-large-v2__orig.npy").astype(np.float32)
    E_cat = np.concatenate([E_bge, E_gte, E_e5], axis=1)

    tfw = TfidfVectorizer(ngram_range=(1, 2), max_features=20000,
                          sublinear_tf=True, min_df=2, max_df=0.95)
    tfc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                          max_features=20000, sublinear_tf=True,
                          min_df=2, max_df=0.95)
    X_tfidf = sparse_hstack([tfw.fit_transform(texts),
                             tfc.fit_transform(texts)]).tocsr()

    oof = {}
    oof["B6_tfidf"] = cv_ridge(X_tfidf, y, kf, alpha=8.0)
    oof["M1_bge"]   = cv_ridge(E_bge, y, kf, alpha=1.0)
    oof["M2_gte"]   = cv_ridge(E_gte, y, kf, alpha=1.0)
    oof["M3_e5"]    = cv_ridge(E_e5,  y, kf, alpha=1.0)
    oof["M4_cat"]   = cv_ridge(E_cat, y, kf, alpha=1.0)
    oof["M6_rank"]  = cv_ridge_rank(E_cat, y, kf, alpha=1.0)

    import xgboost as xgb
    oof_xgb = np.zeros(len(y))
    for tr, vl in kf.split(range(len(y))):
        m = xgb.XGBRegressor(
            n_estimators=1200, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.4,
            reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0,
        ).fit(E_cat[tr], y[tr], verbose=False)
        oof_xgb[vl] = m.predict(E_cat[vl])
    oof["M5_xgb"] = oof_xgb

    # ── 2. Fine-tune OOFs ──
    print("[2] Fine-tune OOFs ...")
    oof["F1_deberta_L_s42"]  = np.load(f"{CACHE_DIR}/deberta_v3_large_oof.npz")["oof"]
    oof["F2_deberta_L_s123"] = np.load(f"{CACHE_DIR}/deberta_v3_large_seed123.npz")["oof"]
    oof["F3_deberta_B_s42"]  = np.load(f"{CACHE_DIR}/deberta_v3_base_seed42.npz")["oof"]
    oof["F4_mathberta_s42"]  = np.load(f"{CACHE_DIR}/mathberta_seed42.npz")["oof"]

    # Derived: seed-ensemble of the 2 deberta-large runs
    oof["F12_deberta_L_seedavg"] = 0.5 * (oof["F1_deberta_L_s42"] + oof["F2_deberta_L_s123"])
    # Derived: average of all FT runs
    oof["F_all_FT_avg"] = np.mean(
        [oof[k] for k in ["F1_deberta_L_s42", "F2_deberta_L_s123",
                          "F3_deberta_B_s42", "F4_mathberta_s42"]], axis=0)

    print("\nBase OOFs:")
    for k, v in oof.items():
        print(f"  {k:24s}  Spearman {sp(y, v):+.4f}  Pearson {pr(y, v):+.4f} "
              f"MAE {mean_absolute_error(y, v):.3f}")

    # Correlation matrix of model preds (tells us which add diversity)
    keys_for_corr = [k for k in oof if not k.startswith("F_all") and k != "F12_deberta_L_seedavg"]
    M = np.column_stack([oof[k] for k in keys_for_corr])
    corr = pd.DataFrame(np.corrcoef(M.T), index=keys_for_corr, columns=keys_for_corr)
    print("\nPearson corr among base preds:")
    print(corr.round(3).to_string())

    # ── 3. Stacks ──
    print("\n" + "=" * 72)
    print("STACKS (Ridge meta, 5-fold CV)")
    print("=" * 72)

    def run_stack(keys, tag, alpha=1.0, rank_cols=False):
        cols = [oof[k] for k in keys]
        if rank_cols:
            cols = [rank01(c) for c in cols]
        X = np.column_stack(cols)
        pred = cv_ridge(X, y, kf, alpha=alpha)
        print(f"  {tag:55s}  α={alpha:<5.2f}  Spearman {sp(y, pred):+.4f}  "
              f"Pearson {pr(y, pred):+.4f}  MAE {mean_absolute_error(y, pred):.3f}")
        return pred

    non_ft = ["B6_tfidf", "M1_bge", "M2_gte", "M3_e5", "M5_xgb", "M6_rank"]
    ft_all = ["F1_deberta_L_s42", "F2_deberta_L_s123",
              "F3_deberta_B_s42", "F4_mathberta_s42"]
    full = non_ft + ft_all

    _ = run_stack(non_ft, "prev stack (no FT)")
    _ = run_stack(non_ft + ["F1_deberta_L_s42"],         "+ F1 deberta-L s42")
    _ = run_stack(non_ft + ["F2_deberta_L_s123"],        "+ F2 deberta-L s123")
    _ = run_stack(non_ft + ["F12_deberta_L_seedavg"],    "+ seed-avg(F1,F2)")
    _ = run_stack(non_ft + ["F12_deberta_L_seedavg", "F3_deberta_B_s42"],
                  "+ seed-avg + F3 deberta-B")
    _ = run_stack(non_ft + ["F12_deberta_L_seedavg", "F3_deberta_B_s42", "F4_mathberta_s42"],
                  "+ seed-avg + F3 + F4")
    s_full = run_stack(full, "all base learners (full stack)")

    print("\n  alpha scan on full stack:")
    best_a, best_sp, best_pred = None, -1, None
    for a in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
        cols = [oof[k] for k in full]
        X = np.column_stack(cols)
        pred = cv_ridge(X, y, kf, alpha=a)
        s = sp(y, pred)
        print(f"    alpha={a:<5.2f}  Spearman {s:+.4f}")
        if s > best_sp:
            best_a, best_sp, best_pred = a, s, pred
    print(f"  best alpha = {best_a}  (Spearman {best_sp:+.4f})")

    print("\n  rank-standardised columns:")
    _ = run_stack(full, "rank-cols full", alpha=1.0, rank_cols=True)

    # ── 4. Non-negative LS blend (sum not constrained) ──
    print("\n[4] NNLS blend (weights ≥ 0) — uses OOFs directly, no extra CV")
    cols = [oof[k] for k in full]
    A = np.column_stack(cols)
    w, _ = nnls(A, y)
    pred_nnls = A @ w
    print("  weights:")
    for k, wk in zip(full, w):
        print(f"    {k:24s}  w = {wk:+.4f}")
    print(f"  Spearman {sp(y, pred_nnls):+.4f}  MAE {mean_absolute_error(y, pred_nnls):.3f}")

    # ── 5. Convex simplex search over all OOFs (maximise Spearman directly) ──
    print("\n[5] Simplex weight search maximising Spearman (hill climb on OOFs)")
    keys = full
    A = np.column_stack([oof[k] for k in keys])
    # warm-start from NNLS normalised
    w = w / w.sum() if w.sum() > 0 else np.ones(len(keys)) / len(keys)
    best_sp_hc = sp(y, A @ w)
    improved = True
    step = 0.02
    for _ in range(200):
        improved = False
        for i in range(len(keys)):
            for j in range(len(keys)):
                if i == j or w[i] < step:
                    continue
                w_try = w.copy()
                w_try[i] -= step; w_try[j] += step
                s = sp(y, A @ w_try)
                if s > best_sp_hc + 1e-5:
                    best_sp_hc = s
                    w = w_try
                    improved = True
        if not improved:
            break
    print("  hill-climbed weights (sum=1):")
    for k, wk in zip(keys, w):
        print(f"    {k:24s}  w = {wk:+.4f}")
    pred_hc = A @ w
    print(f"  Spearman {sp(y, pred_hc):+.4f}  MAE {mean_absolute_error(y, pred_hc):.3f}")

    # Save final predictions
    np.savez(f"{CACHE_DIR}/final_predictions.npz", y=y, pred=best_pred,
             w=w, keys=np.array(keys))
    print(f"\n  saved → {CACHE_DIR}/final_predictions.npz")


if __name__ == "__main__":
    main()
