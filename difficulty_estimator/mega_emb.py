"""
Concat ALL cached embeddings + Ridge → one big base OOF.
"""

import glob
import os

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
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

    paths = sorted(glob.glob(f"{CACHE_DIR}/emb__*.npy"))
    # keep only the "orig"/"query: " variants, skip the augmented test sets
    keep = []
    for p in paths:
        base = os.path.basename(p)
        if "first60" in base or "kwonly" in base or "lenonly" in base: continue
        if "nodigits" in base or "nolatex" in base or "shuffle" in base: continue
        E = np.load(p)
        if E.shape[0] != len(y): continue
        keep.append((base, E))

    print("Keeping:")
    for b, e in keep:
        print(f"  {e.shape}  {b}")

    # L2-normalise per-embedding then concat
    parts = []
    for _, E in keep:
        n = np.linalg.norm(E, axis=1, keepdims=True)
        n[n < 1e-8] = 1
        parts.append(E / n)
    X = np.concatenate(parts, axis=1).astype(np.float32)
    print(f"\nconcat shape = {X.shape}")

    best = (-1, None, None)
    for a in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, vl in kf.split(range(len(y))):
            oof[vl] = Ridge(alpha=a).fit(X[tr], y[tr]).predict(X[vl])
        s = float(spearmanr(y, oof).correlation)
        mae = mean_absolute_error(y, oof)
        print(f"  Ridge α={a:<5.1f}  Spearman {s:+.4f}  MAE {mae:.3f}")
        if s > best[0]: best = (s, a, oof)

    s, a, oof = best
    print(f"\nbest: α={a}  Spearman {s:+.4f}")
    np.savez(f"{CACHE_DIR}/mega_emb_oof.npz",
             y=y, oof=oof, best_alpha=a)
    print(f"saved → {CACHE_DIR}/mega_emb_oof.npz")


if __name__ == "__main__":
    main()
