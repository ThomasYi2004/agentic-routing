"""
FINAL stack: Ridge meta over all 14 base OOFs available.

Auto-discovers every `*_oof.npz` / `*_seed*.npz` / rank-loss file in .cache/.
Also includes the non-FT learners (TF-IDF/embeddings/XGBoost).

Reports:
  - per-base Spearman + MAE
  - correlation matrix (diversity diagnostic)
  - Ridge stack with alpha scan
  - NNLS blend + simplex hill climb on Spearman
  - final comparison vs every baseline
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

VALID_CATEGORIES = {"Number Theory", "Geometry", "Combinatorics", "Algebra",
                    "Inequalities", "Calculus"}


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


def clean_category(raw: str) -> str:
    s = str(raw).split("\n")[0].strip()[:30]
    return s if s in VALID_CATEGORIES else "Other"


def main():
    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].astype(np.float32).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    cat = df["category"].fillna("Other").astype(str).apply(clean_category).values
    src = df["source"].fillna("other").astype(str).values

    # ── non-FT OOFs ──
    print(f"Device: {DEVICE}")
    print("\n[1] Rebuilding non-FT OOFs (feature-engineered + embeddings + XGB) ...")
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

    # ── FT OOFs (14 total possible) ──
    print("\n[2] Fine-tune OOFs ...")
    for name, fn in [
        ("F1_deberta_L_s42_mse",  "deberta_v3_large_oof.npz"),
        ("F2_deberta_L_s123_mse", "deberta_v3_large_seed123.npz"),
        ("F5_deberta_L_s999_mse", "deberta_v3_large_seed999.npz"),
        ("F7_deberta_L_rank_s42", "deberta_v3_large_rank_s42.npz"),
        ("F8_deberta_L_ctx_s777", "deberta_v3_large_ctx_s777.npz"),
        ("F3_deberta_B_s42_mse",  "deberta_v3_base_seed42.npz"),
        ("F6_deberta_B_s123_mse", "deberta_v3_base_seed123.npz"),
        ("F4_mathberta_s42_mse",  "mathberta_seed42.npz"),
    ]:
        p = os.path.join(CACHE_DIR, fn)
        if os.path.exists(p):
            oof[name] = np.load(p)["oof"].astype(np.float64)
            print(f"  + {name}")

    # auto-discover any additional *_oof.npz (e.g. big-embedding Ridge OOFs)
    import glob
    skip_files = {"stack_final.npz", "final_oof.npz", "m9_oof.npz",
                  "deberta_v3_large_oof.npz"}  # already loaded as F1
    existing_oof = [v for v in oof.values()]
    for p in sorted(glob.glob(os.path.join(CACHE_DIR, "*_oof.npz"))):
        base = os.path.basename(p)
        if base in skip_files:
            continue
        try:
            arr = np.load(p)
            if "oof" not in arr.files: continue
            tag = "X_" + base.replace("_oof.npz", "")
            if tag in oof: continue
            v = arr["oof"].astype(np.float64)
            if v.shape != y.shape: continue
            # skip duplicates of already-loaded OOFs
            if any(np.allclose(v, e) for e in existing_oof):
                continue
            oof[tag] = v
            existing_oof.append(v)
            print(f"  + {tag}")
        except Exception as e:
            print(f"  ! skip {base}: {e}")

    # derived: average of all deberta-large seeds under different losses
    ft_L_mse = [k for k in oof if k.startswith("F") and "deberta_L" in k and "mse" in k]
    if len(ft_L_mse) > 1:
        oof["Fens_deberta_L_mse"] = np.mean([oof[k] for k in ft_L_mse], axis=0)
    ft_L_all = [k for k in oof if "deberta_L" in k]
    if len(ft_L_all) > 1:
        oof["Fens_deberta_L_all"] = np.mean([oof[k] for k in ft_L_all], axis=0)

    print("\nBase OOF scores:")
    for k, v in oof.items():
        print(f"  {k:32s}  Spearman {sp(y, v):+.4f}  Pearson {pr(y, v):+.4f}  "
              f"MAE {mean_absolute_error(y, v):.3f}")

    # ── 3. Ridge stack full ──
    print("\n" + "=" * 88)
    print("RIDGE STACK")
    print("=" * 88)
    # stack over *atomic* base preds only (drop derived ensembles to avoid collinearity)
    atomic = [k for k in oof if not k.startswith("Fens_")]
    A = np.column_stack([oof[k] for k in atomic])
    print(f"  atomic base count: {len(atomic)}")

    best_sp, best_a, best_pred = -1, None, None
    for a in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]:
        pred = cv_ridge(A, y, kf, alpha=a)
        s = sp(y, pred)
        print(f"    Ridge α={a:<6.2f}  Spearman {s:+.4f}  MAE {mean_absolute_error(y, pred):.3f}")
        if s > best_sp:
            best_sp, best_a, best_pred = s, a, pred
    print(f"  → best α = {best_a}, Spearman {best_sp:+.4f}")

    # ── 4. NNLS & simplex blend ──
    print("\n" + "=" * 88)
    print("NNLS BLEND (weights ≥ 0)")
    print("=" * 88)
    w, _ = nnls(A, y)
    pred_nnls = A @ w
    print(f"  Spearman {sp(y, pred_nnls):+.4f}  MAE {mean_absolute_error(y, pred_nnls):.3f}")
    for k, wk in zip(atomic, w):
        if wk > 1e-3:
            print(f"    w({k:32s}) = {wk:+.4f}")

    print("\n" + "=" * 88)
    print("SIMPLEX HILL CLIMB (maximise Spearman directly, weights ≥ 0, sum=1)")
    print("=" * 88)
    w = w / w.sum() if w.sum() > 0 else np.ones(len(atomic)) / len(atomic)
    best = sp(y, A @ w)
    for step in (0.04, 0.02, 0.01):
        for _ in range(400):
            improved = False
            for i in range(len(atomic)):
                for j in range(len(atomic)):
                    if i == j or w[i] < step:
                        continue
                    w_try = w.copy()
                    w_try[i] -= step; w_try[j] += step
                    s = sp(y, A @ w_try)
                    if s > best + 1e-5:
                        best = s
                        w = w_try
                        improved = True
            if not improved:
                break
    pred_hc = A @ w
    print(f"  Spearman {sp(y, pred_hc):+.4f}  MAE {mean_absolute_error(y, pred_hc):.3f}")
    print("  weights (non-zero):")
    for k, wk in sorted(zip(atomic, w), key=lambda kv: -kv[1]):
        if wk > 1e-3:
            print(f"    w({k:32s}) = {wk:+.4f}")

    # ── 5. Final comparison table vs baselines ──
    print("\n" + "=" * 88)
    print("FINAL COMPARISON (5-fold CV, seed=42) — all models")
    print("=" * 88)
    # compute trivial baselines for the comparison
    oof_cat = np.zeros(len(y))
    oof_src = np.zeros(len(y))
    for tr, vl in kf.split(range(len(y))):
        gc = pd.Series(y[tr]).groupby(pd.Series(cat[tr])).mean()
        gs = pd.Series(y[tr]).groupby(pd.Series(src[tr])).mean()
        gm = y[tr].mean()
        oof_cat[vl] = np.asarray([gc.get(c, gm) for c in cat[vl]])
        oof_src[vl] = np.asarray([gs.get(s, gm) for s in src[vl]])
    oof_mean = np.zeros(len(y))
    for tr, vl in kf.split(range(len(y))):
        oof_mean[vl] = y[tr].mean()

    finals = [
        ("B0 global mean",                         oof_mean),
        ("B1 category-mean target",                oof_cat),
        ("B2 source-mean target",                  oof_src),
        *[(k, v) for k, v in oof.items()],
        ("STACK best Ridge",                       best_pred),
        ("SIMPLEX hill-climb",                     pred_hc),
    ]
    tbl = sorted(finals, key=lambda kv: -sp(y, kv[1]))
    for name, p in tbl:
        print(f"  {name:42s}  Spearman {sp(y, p):+.4f}  "
              f"Pearson {pr(y, p):+.4f}  MAE {mean_absolute_error(y, p):.3f}")

    best_name, best_p = tbl[0]
    print(f"\n>>> BEST: {best_name} — Spearman {sp(y, best_p):+.4f} <<<")
    print("\nImprovement over baselines:")
    for bn in ["B0 global mean", "B1 category-mean target", "M1_bge",
              "B6_tfidf", "F2_deberta_L_s123_mse"]:
        b = [p for n, p in finals if n == bn]
        if b:
            print(f"  vs {bn:32s}  Δ Spearman = "
                  f"{sp(y, best_p) - sp(y, b[0]):+.4f}")

    # save for downstream
    np.savez(f"{CACHE_DIR}/stack_final.npz",
             y=y, best_pred=best_p, simplex_pred=pred_hc,
             simplex_w=w, simplex_keys=np.array(atomic))
    print(f"\n  saved → {CACHE_DIR}/stack_final.npz")


if __name__ == "__main__":
    main()
