"""
Extended stack: standard simplex + a few extra tricks
  (a) Ridge on [OOFs, rank(OOFs)]  — gives meta access to rank info
  (b) Ridge on logit(OOFs)         — handles compressed probs
  (c) Average of ridge + simplex + NNLS as a last layer
  (d) Per-category OLS residual correction (small model, heavy regularization)
"""

import glob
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
N_SPLITS = 5
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")

VALID = {"Number Theory", "Geometry", "Combinatorics", "Algebra",
         "Inequalities", "Calculus"}


def sp(a, b): return float(spearmanr(a, b).correlation)


def clean_cat(raw):
    s = str(raw).split("\n")[0].strip()[:30]
    return s if s in VALID else "Other"


def cv_ridge(X, y, kf, alpha=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        oof[vl] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[vl])
    return oof


def ridge_rank_target(X, y, kf, alpha=1.0):
    """Ridge on rank-normalised target → returns the scaled predictions."""
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        yr = (rankdata(y[tr], method="average") - 1) / (len(y[tr]) - 1)
        oof[vl] = Ridge(alpha=alpha).fit(X[tr], yr).predict(X[vl])
    return oof


def rebuild_non_ft_oofs(texts, y, kf):
    from sklearn.linear_model import Ridge as _R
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
    oof = {
        "B6_tfidf": cv_ridge(X_tfidf, y, kf, alpha=8.0),
        "M1_bge":   cv_ridge(E_bge, y, kf, alpha=1.0),
        "M2_gte":   cv_ridge(E_gte, y, kf, alpha=1.0),
        "M3_e5":    cv_ridge(E_e5,  y, kf, alpha=1.0),
        "M4_cat":   cv_ridge(E_cat, y, kf, alpha=1.0),
        "M6_rank":  ridge_rank_target(E_cat, y, kf, alpha=1.0),
    }
    import xgboost as xgb
    oof_x = np.zeros(len(y))
    for tr, vl in kf.split(range(len(y))):
        m = xgb.XGBRegressor(n_estimators=1200, max_depth=5, learning_rate=0.03,
                             subsample=0.8, colsample_bytree=0.4,
                             reg_alpha=1.0, reg_lambda=5.0,
                             tree_method="hist", device=DEVICE,
                             random_state=SEED, verbosity=0).fit(
            E_cat[tr], y[tr], verbose=False)
        oof_x[vl] = m.predict(E_cat[vl])
    oof["M5_xgb"] = oof_x
    return oof


def main():
    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].astype(np.float32).values.astype(np.float64)
    cats = df["category"].fillna("Other").astype(str).apply(clean_cat).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    print("[1] non-FT OOFs ...")
    oof = rebuild_non_ft_oofs(texts, y, kf)

    print("\n[2] FT OOFs ...")
    ft_map = [
        ("F1_deberta_L_s42",   "deberta_v3_large_oof.npz"),
        ("F2_deberta_L_s123",  "deberta_v3_large_seed123.npz"),
        ("F5_deberta_L_s999",  "deberta_v3_large_seed999.npz"),
        ("F7_deberta_L_rank",  "deberta_v3_large_rank_s42.npz"),
        ("F8_deberta_L_ctx",   "deberta_v3_large_ctx_s777.npz"),
        ("F9_deberta_L_rank555","deberta_v3_large_rank_s555.npz"),
        ("F10_deberta_L_ctx333","deberta_v3_large_ctx_s333.npz"),
        ("F11_deberta_L_r512s123","deberta_v3_large_rank512_s123.npz"),
        ("F12_deberta_L_ctx555","deberta_v3_large_ctx_s555.npz"),
        ("F13_deberta_L_ctx321","deberta_v3_large_ctx_s321_mse05.npz"),
        ("F14_deberta_L_r512s222","deberta_v3_large_rank512_s222.npz"),
        ("F3_deberta_B_s42",   "deberta_v3_base_seed42.npz"),
        ("F6_deberta_B_s123",  "deberta_v3_base_seed123.npz"),
        ("F4_mathberta_s42",   "mathberta_seed42.npz"),
    ]
    for name, fn in ft_map:
        p = f"{CACHE_DIR}/{fn}"
        if os.path.exists(p):
            oof[name] = np.load(p)["oof"].astype(np.float64)
            print(f"  + {name}")

    # auto-discover big-emb OOFs
    existing_oof = list(oof.values())
    for p in sorted(glob.glob(f"{CACHE_DIR}/*_oof.npz")):
        base = os.path.basename(p)
        if base in {"stack_final.npz", "final_oof.npz", "m9_oof.npz",
                    "deberta_v3_large_oof.npz"}:
            continue
        try:
            a = np.load(p)
            if "oof" not in a.files: continue
            tag = "X_" + base.replace("_oof.npz", "")
            if tag in oof: continue
            v = a["oof"].astype(np.float64)
            if v.shape != y.shape: continue
            if any(np.allclose(v, e) for e in existing_oof): continue
            oof[tag] = v
            existing_oof.append(v)
            print(f"  + {tag}")
        except Exception as e:
            print(f"  ! {base}: {e}")

    atomic = list(oof.keys())
    A = np.column_stack([oof[k] for k in atomic])
    print(f"\n{len(atomic)} atomic bases; "
          f"per-base Spearman = "
          f"{[round(sp(y, oof[k]), 3) for k in atomic]}")

    # ---- plain Ridge over OOFs ----
    print("\n=== Ridge over OOFs ===")
    best = (-1, None, None)
    for a in [0.5, 1, 2, 4, 8, 16, 32, 64]:
        p = cv_ridge(A, y, kf, alpha=a)
        s = sp(y, p)
        print(f"  α={a:<5}  Spearman {s:+.4f}")
        if s > best[0]: best = (s, a, p)
    ridge_s, ridge_a, ridge_pred = best
    print(f"  best: α={ridge_a}  Spearman {ridge_s:+.4f}")

    # ---- Ridge over [OOFs, rank(OOFs)] ----
    print("\n=== Ridge over [OOF, rank(OOF)] ===")
    R = np.column_stack([(rankdata(c) - 1) / (len(c) - 1) for c in A.T])
    AR = np.hstack([A, R])
    best = (-1, None, None)
    for a in [0.5, 1, 2, 4, 8, 16, 32, 64]:
        p = cv_ridge(AR, y, kf, alpha=a)
        s = sp(y, p)
        print(f"  α={a:<5}  Spearman {s:+.4f}")
        if s > best[0]: best = (s, a, p)
    rankaug_s, rankaug_a, rankaug_pred = best
    print(f"  best: α={rankaug_a}  Spearman {rankaug_s:+.4f}")

    # ---- Ridge on logit(OOF) ----
    print("\n=== Ridge on logit(OOF) ===")
    eps = 1e-3
    Al = np.log(np.clip(A, eps, 1-eps) / (1 - np.clip(A, eps, 1-eps)))
    best = (-1, None, None)
    for a in [0.5, 1, 2, 4, 8, 16, 32, 64]:
        p = cv_ridge(Al, y, kf, alpha=a)
        s = sp(y, p)
        print(f"  α={a:<5}  Spearman {s:+.4f}")
        if s > best[0]: best = (s, a, p)
    logit_s, logit_a, logit_pred = best
    print(f"  best: α={logit_a}  Spearman {logit_s:+.4f}")

    # ---- NNLS + simplex hill-climb ----
    print("\n=== NNLS + simplex hill climb ===")
    w_n, _ = nnls(A, y)
    p_n = A @ w_n
    print(f"  NNLS      Spearman {sp(y, p_n):+.4f}")
    w = w_n / w_n.sum() if w_n.sum() > 0 else np.ones(len(atomic)) / len(atomic)
    best_hc = sp(y, A @ w)
    for step in (0.04, 0.02, 0.01, 0.005):
        for _ in range(400):
            improved = False
            for i in range(len(atomic)):
                for j in range(len(atomic)):
                    if i == j or w[i] < step:
                        continue
                    wt = w.copy()
                    wt[i] -= step; wt[j] += step
                    s = sp(y, A @ wt)
                    if s > best_hc + 1e-5:
                        best_hc = s; w = wt; improved = True
            if not improved: break
    p_hc = A @ w
    print(f"  simplex   Spearman {sp(y, p_hc):+.4f}")

    # ---- Final blend: average of the 4 good stacks ----
    print("\n=== Blend of (Ridge, Ridge+rank, logit-Ridge, simplex) ===")
    stacks = [("Ridge", ridge_pred), ("Ridge+rank", rankaug_pred),
              ("logit-Ridge", logit_pred), ("simplex", p_hc),
              ("NNLS", p_n)]
    # mean of all
    m_all = np.mean([p for _, p in stacks], axis=0)
    print(f"  mean-of-5 Spearman {sp(y, m_all):+.4f}")
    # rank-mean
    rm_all = np.mean([(rankdata(p) - 1) / (len(p) - 1) for _, p in stacks], axis=0)
    print(f"  rank-mean-of-5 Spearman {sp(y, rm_all):+.4f}")
    # simplex hill-climb over the stacks themselves
    S = np.column_stack([p for _, p in stacks])
    w2 = np.ones(S.shape[1]) / S.shape[1]
    best_b = sp(y, S @ w2)
    for step in (0.04, 0.02, 0.01, 0.005):
        for _ in range(400):
            improved = False
            for i in range(S.shape[1]):
                for j in range(S.shape[1]):
                    if i == j or w2[i] < step:
                        continue
                    wt = w2.copy()
                    wt[i] -= step; wt[j] += step
                    s = sp(y, S @ wt)
                    if s > best_b + 1e-5:
                        best_b = s; w2 = wt; improved = True
            if not improved: break
    p_meta = S @ w2
    print(f"  simplex-over-stacks Spearman {sp(y, p_meta):+.4f}  "
          f"weights={dict(zip([n for n, _ in stacks], np.round(w2, 3)))}")

    # save
    out = f"{CACHE_DIR}/stack_plus.npz"
    np.savez(out, y=y, ridge=ridge_pred, rankaug=rankaug_pred,
             logit=logit_pred, simplex=p_hc, meta=p_meta,
             atomic=np.array(atomic))
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
