"""
Mega_emb v2: add qwen2-7B to the concat; try MSE and rank targets.
"""

import glob
import os

import numpy as np
from datasets import load_dataset
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
SEED = 42
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def main():
    df = load_dataset(DATASET, split="train").to_pandas()
    y = df[TARGET].astype(np.float32).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    parts = []
    for p in sorted(glob.glob(f"{CACHE_DIR}/emb__*.npy")):
        base = os.path.basename(p)
        if any(x in base for x in ["first60", "kwonly", "lenonly",
                                   "nodigits", "nolatex", "shuffle"]):
            continue
        E = np.load(p)
        if E.shape[0] != len(y): continue
        n = np.linalg.norm(E, axis=1, keepdims=True); n[n < 1e-8] = 1
        parts.append(E / n)
        print(f"  + {E.shape}  {base}")
    X = np.concatenate(parts, axis=1).astype(np.float32)
    print(f"\nconcat shape = {X.shape}\n")

    # MSE target
    best_mse = (-1, None, None)
    for a in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, vl in kf.split(range(len(y))):
            oof[vl] = Ridge(alpha=a).fit(X[tr], y[tr]).predict(X[vl])
        s = float(spearmanr(y, oof).correlation)
        print(f"  MSE  Ridge α={a:<5.1f}  Spearman {s:+.4f}")
        if s > best_mse[0]: best_mse = (s, a, oof)

    # rank target
    best_rnk = (-1, None, None)
    for a in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, vl in kf.split(range(len(y))):
            yr = (rankdata(y[tr], method="average") - 1) / (len(y[tr]) - 1)
            oof[vl] = Ridge(alpha=a).fit(X[tr], yr).predict(X[vl])
        s = float(spearmanr(y, oof).correlation)
        print(f"  RANK Ridge α={a:<5.1f}  Spearman {s:+.4f}")
        if s > best_rnk[0]: best_rnk = (s, a, oof)

    np.savez(f"{CACHE_DIR}/megaV2_mse_oof.npz", y=y, oof=best_mse[2],
             best_alpha=best_mse[1])
    np.savez(f"{CACHE_DIR}/megaV2_rnk_oof.npz", y=y, oof=best_rnk[2],
             best_alpha=best_rnk[1])
    print(f"\n  MSE best {best_mse[0]:+.4f}, RANK best {best_rnk[0]:+.4f}")


if __name__ == "__main__":
    main()
