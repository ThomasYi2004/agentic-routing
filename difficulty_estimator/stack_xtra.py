"""
Extra stacking tricks on top of the 21-base stack_plus output.
  (1) Rank-average of top-K bases (no weights)
  (2) Simplex hill climb with intermediate power transformations
  (3) Blend stack with top single model
  (4) Light XGBoost meta with heavy reg on top-K bases
  (5) Spearman-weighted rank blend
"""

import glob
import os

import numpy as np
from datasets import load_dataset
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
SEED = 42
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def sp(a, b): return float(spearmanr(a, b).correlation)


def load_all_oofs(y):
    """Load every *_oof.npz including stack_plus bases — returns dict."""
    oofs = {}
    # the exact list re-used by stack_plus.py
    from stack_plus import rebuild_non_ft_oofs
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    oofs.update(rebuild_non_ft_oofs(texts, y.astype(np.float64), kf))
    ft_map = [
        ("F1_deberta_L_s42",  "deberta_v3_large_oof.npz"),
        ("F2_deberta_L_s123", "deberta_v3_large_seed123.npz"),
        ("F5_deberta_L_s999", "deberta_v3_large_seed999.npz"),
        ("F7_deberta_L_rank", "deberta_v3_large_rank_s42.npz"),
        ("F8_deberta_L_ctx",  "deberta_v3_large_ctx_s777.npz"),
        ("F9_deberta_L_rank555","deberta_v3_large_rank_s555.npz"),
        ("F3_deberta_B_s42",  "deberta_v3_base_seed42.npz"),
        ("F6_deberta_B_s123", "deberta_v3_base_seed123.npz"),
        ("F4_mathberta_s42",  "mathberta_seed42.npz"),
    ]
    for name, fn in ft_map:
        p = f"{CACHE_DIR}/{fn}"
        if os.path.exists(p):
            oofs[name] = np.load(p)["oof"].astype(np.float64)
    existing_oof = list(oofs.values())
    for p in sorted(glob.glob(f"{CACHE_DIR}/*_oof.npz")):
        base = os.path.basename(p)
        if base in {"stack_final.npz", "final_oof.npz", "m9_oof.npz",
                    "deberta_v3_large_oof.npz", "stack_plus.npz"}:
            continue
        try:
            a = np.load(p)
            if "oof" not in a.files: continue
            tag = "X_" + base.replace("_oof.npz", "")
            if tag in oofs: continue
            v = a["oof"].astype(np.float64)
            if v.shape != y.shape: continue
            if any(np.allclose(v, e) for e in existing_oof): continue
            oofs[tag] = v
            existing_oof.append(v)
        except Exception:
            pass
    return oofs


def main():
    df = load_dataset(DATASET, split="train").to_pandas()
    y = df[TARGET].astype(np.float32).values

    oofs = load_all_oofs(y)
    keys = list(oofs.keys())
    scores = {k: sp(y, oofs[k]) for k in keys}
    ranked = sorted(keys, key=lambda k: -scores[k])
    print(f"Loaded {len(keys)} bases.")
    for k in ranked[:10]:
        print(f"  {k:30s}  Spearman {scores[k]:+.4f}")

    # (1) Rank-average of top-K bases
    print("\n(1) Rank-average of top-K bases:")
    for K in [3, 5, 7, 10, 15, 20, len(keys)]:
        top = ranked[:K]
        avg = np.mean([(rankdata(oofs[k]) - 1) / (len(y) - 1) for k in top],
                      axis=0)
        print(f"  top-{K:<3}  Spearman {sp(y, avg):+.4f}")

    # (2) Spearman-weighted rank average
    print("\n(2) Spearman-weighted rank-average:")
    for K in [5, 10, 15, 20, len(keys)]:
        top = ranked[:K]
        wts = np.array([scores[k]**3 for k in top])
        wts /= wts.sum()
        ranks = np.column_stack([(rankdata(oofs[k]) - 1) / (len(y) - 1)
                                 for k in top])
        avg = ranks @ wts
        print(f"  top-{K:<3}  Spearman {sp(y, avg):+.4f}")

    # (3) Simplex + blend with top-1 single
    print("\n(3) simplex + lambda * top1_single:")
    stk = np.load(f"{CACHE_DIR}/stack_plus.npz", allow_pickle=True)
    sx = stk["simplex"].astype(np.float64)
    top1 = oofs[ranked[0]]
    print(f"  simplex alone               Spearman {sp(y, sx):+.4f}")
    print(f"  top1 alone ({ranked[0]})    Spearman {sp(y, top1):+.4f}")
    for lam in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
        blend = (1 - lam) * sx + lam * top1
        print(f"  λ={lam:<4}  Spearman {sp(y, blend):+.4f}")
    # rank-space blend (Spearman is rank-based; rank blend may be better)
    sx_r = (rankdata(sx) - 1) / (len(y) - 1)
    top1_r = (rankdata(top1) - 1) / (len(y) - 1)
    for lam in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
        blend = (1 - lam) * sx_r + lam * top1_r
        print(f"  rank λ={lam:<4}  Spearman {sp(y, blend):+.4f}")

    # (4) XGBoost meta on top-K bases, heavily regularized
    print("\n(4) XGBoost meta on top-K bases (heavy reg, 5-fold):")
    import xgboost as xgb
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    for K in [8, 12, 17]:
        top = ranked[:K]
        X = np.column_stack([oofs[k] for k in top])
        oof = np.zeros(len(y))
        for tr, vl in kf.split(range(len(y))):
            m = xgb.XGBRegressor(
                n_estimators=500, max_depth=3, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=5.0, reg_lambda=20.0,
                min_child_weight=20,
                tree_method="hist", device=device,
                random_state=SEED, verbosity=0,
            ).fit(X[tr], y[tr], verbose=False)
            oof[vl] = m.predict(X[vl])
        print(f"  XGB top-{K:<3}  Spearman {sp(y, oof):+.4f}  MAE {mean_absolute_error(y, oof):.3f}")

    # (5) Blend stack_plus outputs (load stack_plus.npz):
    print("\n(5) Blend stack_plus components via simplex over them:")
    cmps = {k: stk[k].astype(np.float64) for k in
            ["ridge", "rankaug", "logit", "simplex"]}
    for k, v in cmps.items():
        print(f"  {k:10s}  Spearman {sp(y, v):+.4f}")
    S = np.column_stack(list(cmps.values()))
    w = np.ones(S.shape[1]) / S.shape[1]
    best = sp(y, S @ w)
    for step in (0.04, 0.02, 0.01, 0.005):
        for _ in range(400):
            improved = False
            for i in range(S.shape[1]):
                for j in range(S.shape[1]):
                    if i == j or w[i] < step: continue
                    wt = w.copy()
                    wt[i] -= step; wt[j] += step
                    s = sp(y, S @ wt)
                    if s > best + 1e-5:
                        best = s; w = wt; improved = True
            if not improved: break
    print(f"  simplex-over-stack-components Spearman {sp(y, S @ w):+.4f}  "
          f"w={dict(zip(cmps.keys(), np.round(w, 3)))}")


if __name__ == "__main__":
    main()
