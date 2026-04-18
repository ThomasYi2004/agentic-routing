"""
Gradient-boosting meta on OOFs with strict regularization + early stopping
(nested 5-fold). Also tries LightGBM rank objective with groups.
"""

import glob
import os
import warnings

import numpy as np
from datasets import load_dataset
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
SEED = 42
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def sp(a, b): return float(spearmanr(a, b).correlation)


def main():
    df = load_dataset(DATASET, split="train").to_pandas()
    y = df[TARGET].astype(np.float32).values

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    from stack_plus import rebuild_non_ft_oofs
    texts = df["problem"].astype(str).tolist()
    oofs = rebuild_non_ft_oofs(texts, y.astype(np.float64), kf)
    for name, fn in [
        ("F1_deberta_L_s42",  "deberta_v3_large_oof.npz"),
        ("F2_deberta_L_s123", "deberta_v3_large_seed123.npz"),
        ("F5_deberta_L_s999", "deberta_v3_large_seed999.npz"),
        ("F7_deberta_L_rank", "deberta_v3_large_rank_s42.npz"),
        ("F8_deberta_L_ctx",  "deberta_v3_large_ctx_s777.npz"),
        ("F9_rank555",        "deberta_v3_large_rank_s555.npz"),
        ("F10_ctx333",        "deberta_v3_large_ctx_s333.npz"),
        ("F11_r512_s123",     "deberta_v3_large_rank512_s123.npz"),
        ("F3_deberta_B_s42",  "deberta_v3_base_seed42.npz"),
        ("F6_deberta_B_s123", "deberta_v3_base_seed123.npz"),
        ("F4_mathberta_s42",  "mathberta_seed42.npz"),
    ]:
        p = f"{CACHE_DIR}/{fn}"
        if os.path.exists(p):
            oofs[name] = np.load(p)["oof"].astype(np.float64)
    existing = list(oofs.values())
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
            if any(np.allclose(v, e) for e in existing): continue
            oofs[tag] = v; existing.append(v)
        except Exception:
            pass

    keys = list(oofs.keys())
    scores = {k: sp(y.astype(np.float64), oofs[k]) for k in keys}
    ranked = sorted(keys, key=lambda k: -scores[k])
    print(f"{len(keys)} bases")

    X = np.column_stack([oofs[k] for k in keys]).astype(np.float32)
    print(f"X shape: {X.shape}")

    # LightGBM rank - uses scaled rank targets per fold
    print("\n=== LightGBM Ranker (rank:lambdarank) on all bases ===")
    try:
        import lightgbm as lgb
        for K in [8, 15, len(keys)]:
            top = ranked[:K]
            X_sub = np.column_stack([oofs[k] for k in top]).astype(np.float32)
            oof = np.zeros(len(y), dtype=np.float64)
            for tr, vl in kf.split(range(len(y))):
                # rank labels integer 0..n-1, a single group
                yt = rankdata(y[tr], method="ordinal").astype(int) - 1
                grp_tr = [len(tr)]
                m = lgb.LGBMRanker(
                    objective="lambdarank",
                    n_estimators=400, max_depth=3, learning_rate=0.03,
                    num_leaves=7, min_child_samples=50,
                    reg_alpha=1.0, reg_lambda=5.0,
                    subsample=0.8, colsample_bytree=0.7,
                    random_state=SEED, verbose=-1,
                )
                m.fit(X_sub[tr], yt, group=grp_tr)
                oof[vl] = m.predict(X_sub[vl])
            print(f"  LGBM-rank top-{K:<3}  Spearman {sp(y, oof):+.4f}")
    except Exception as e:
        print(f"  lgb error: {e}")

    # XGBRegressor + early stop (nested CV for early stopping)
    print("\n=== XGBRegressor on rank(y) with early stopping ===")
    import xgboost as xgb
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    for K in [8, 12, 18, len(keys)]:
        top = ranked[:K]
        X_sub = np.column_stack([oofs[k] for k in top]).astype(np.float32)
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, vl in kf.split(range(len(y))):
            # scale rank target to [0,1]
            yr = (rankdata(y[tr], method="average") - 1) / (len(tr) - 1)
            # inner hold-out for early stop
            rng = np.random.default_rng(SEED)
            idx = rng.permutation(len(tr)); cut = int(len(tr) * 0.85)
            itr, ivl = tr[idx[:cut]], tr[idx[cut:]]
            yr_tr = (rankdata(y[itr], method="average") - 1) / (len(itr) - 1)
            yr_vl = (rankdata(y[ivl], method="average") - 1) / (len(ivl) - 1)
            m = xgb.XGBRegressor(
                n_estimators=800, max_depth=3, learning_rate=0.02,
                subsample=0.75, colsample_bytree=0.6,
                reg_alpha=2.0, reg_lambda=10.0,
                min_child_weight=40,
                tree_method="hist", device=device,
                random_state=SEED, verbosity=0,
                early_stopping_rounds=50,
            )
            m.fit(X_sub[itr], yr_tr, eval_set=[(X_sub[ivl], yr_vl)], verbose=False)
            oof[vl] = m.predict(X_sub[vl])
        print(f"  XGB-rank top-{K:<3}  Spearman {sp(y, oof):+.4f}")

    # Blend GBM meta with existing simplex
    stk = np.load(f"{CACHE_DIR}/stack_plus.npz", allow_pickle=True)
    sx = stk["simplex"].astype(np.float64)
    print(f"\nsimplex alone  {sp(y, sx):+.4f}")


if __name__ == "__main__":
    main()
