"""
Rank-objective XGBoost meta-learner on top-K OOF bases.
Uses rank:pairwise with a single group (all samples one query).
"""

import glob
import os

import numpy as np
import xgboost as xgb
from datasets import load_dataset
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import KFold

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
SEED = 42
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def sp(a, b): return float(spearmanr(a, b).correlation)


def load_all_oofs(y):
    from stack_plus import rebuild_non_ft_oofs
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    oofs = rebuild_non_ft_oofs(texts, y.astype(np.float64), kf)
    for name, fn in [
        ("F1_deberta_L_s42",  "deberta_v3_large_oof.npz"),
        ("F2_deberta_L_s123", "deberta_v3_large_seed123.npz"),
        ("F5_deberta_L_s999", "deberta_v3_large_seed999.npz"),
        ("F7_deberta_L_rank", "deberta_v3_large_rank_s42.npz"),
        ("F8_deberta_L_ctx",  "deberta_v3_large_ctx_s777.npz"),
        ("F9_rank555",        "deberta_v3_large_rank_s555.npz"),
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
            oofs[tag] = v
            existing.append(v)
        except Exception:
            pass
    return oofs


def main():
    df = load_dataset(DATASET, split="train").to_pandas()
    y = df[TARGET].astype(np.float32).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oofs = load_all_oofs(y)
    keys = list(oofs.keys())
    scores = {k: sp(y, oofs[k]) for k in keys}
    ranked = sorted(keys, key=lambda k: -scores[k])
    print(f"bases: {len(keys)}")

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    for K in [8, 12, 17, len(keys)]:
        top = ranked[:K]
        X = np.column_stack([oofs[k] for k in top])
        oof = np.zeros(len(y))
        # XGBRanker with one group per fold
        for tr, vl in kf.split(range(len(y))):
            yr_tr = rankdata(y[tr], method="average")  # integer-like ranks
            grp_tr = np.array([len(tr)])
            m = xgb.XGBRanker(
                objective="rank:pairwise",
                n_estimators=400, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=3.0, reg_lambda=10.0,
                tree_method="hist", device=device,
                random_state=SEED, verbosity=0,
            )
            m.fit(X[tr], yr_tr, group=grp_tr)
            oof[vl] = m.predict(X[vl])
        s = sp(y, oof)
        print(f"  XGBRanker top-{K:<3}  Spearman {s:+.4f}")

    # Combine with simplex
    stk = np.load(f"{CACHE_DIR}/stack_plus.npz", allow_pickle=True)
    sx = stk["simplex"].astype(np.float64)
    # rank blend
    for alpha in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]:
        blend = alpha * rankdata(oof) / len(y) + (1 - alpha) * rankdata(sx) / len(y)
        print(f"  simplex-ranker α={alpha:<4}  Spearman {sp(y, blend):+.4f}")


if __name__ == "__main__":
    main()
