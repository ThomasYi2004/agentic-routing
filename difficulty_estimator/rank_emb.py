"""
Rank-target Ridge on the strongest embeddings.
Produces *_ranktgt_oof.npz for the stack to pick up.
"""

import os

import numpy as np
from datasets import load_dataset
from scipy.stats import rankdata, spearmanr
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

    for name, fn in [
        ("qwen2_7b",  "emb__Alibaba-NLP_gte-Qwen2-7B-instruct__gte_qwen2_7b.npy"),
        ("qwen2_1_5b","emb__Alibaba-NLP_gte-Qwen2-1.5B-instruct__gte_qwen2_1_5b.npy"),
    ]:
        p = os.path.join(CACHE_DIR, fn)
        if not os.path.exists(p):
            print(f"skip (missing): {fn}"); continue
        E = np.load(p).astype(np.float32)
        n = np.linalg.norm(E, axis=1, keepdims=True); n[n < 1e-8] = 1
        E = E / n
        best = (-1, None, None)
        for a in [0.5, 1, 2, 4, 8, 16, 32]:
            oof = np.zeros(len(y), dtype=np.float64)
            for tr, vl in kf.split(range(len(y))):
                yr = (rankdata(y[tr], method="average") - 1) / (len(y[tr]) - 1)
                oof[vl] = Ridge(alpha=a).fit(E[tr], yr).predict(E[vl])
            s = float(spearmanr(y, oof).correlation)
            print(f"  {name} α={a:<5} Spearman {s:+.4f}")
            if s > best[0]: best = (s, a, oof)
        out = os.path.join(CACHE_DIR, f"{name}_ranktgt_oof.npz")
        np.savez(out, y=y, oof=best[2], best_alpha=best[1])
        print(f"  → saved {out} (Spearman {best[0]:+.4f})")


if __name__ == "__main__":
    main()
