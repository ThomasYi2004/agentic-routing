"""
Simplex hill-climb on RANK-transformed bases. Since Spearman depends only on
ranks, making each base rank-uniform may help the linear combination find a
global rank-mixing optimum that raw-value simplex misses.
"""

import glob
import os

import numpy as np
from datasets import load_dataset
from scipy.optimize import nnls
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import KFold

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
SEED = 42
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def sp(a, b): return float(spearmanr(a, b).correlation)


def hill_climb(A, y, w0, steps=(0.04, 0.02, 0.01, 0.005, 0.002)):
    w = w0.copy()
    best = sp(y, A @ w)
    for step in steps:
        for _ in range(600):
            improved = False
            for i in range(len(w)):
                for j in range(len(w)):
                    if i == j or w[i] < step: continue
                    wt = w.copy()
                    wt[i] -= step; wt[j] += step
                    s = sp(y, A @ wt)
                    if s > best + 1e-5:
                        best = s; w = wt; improved = True
            if not improved: break
    return w, best


def main():
    df = load_dataset(DATASET, split="train").to_pandas()
    y = df[TARGET].astype(np.float32).values.astype(np.float64)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    from stack_plus import rebuild_non_ft_oofs
    texts = df["problem"].astype(str).tolist()
    oofs = rebuild_non_ft_oofs(texts, y, kf)
    for name, fn in [
        ("F1_deberta_L_s42",  "deberta_v3_large_oof.npz"),
        ("F2_deberta_L_s123", "deberta_v3_large_seed123.npz"),
        ("F5_deberta_L_s999", "deberta_v3_large_seed999.npz"),
        ("F7_deberta_L_rank", "deberta_v3_large_rank_s42.npz"),
        ("F8_deberta_L_ctx",  "deberta_v3_large_ctx_s777.npz"),
        ("F9_deberta_L_rank555","deberta_v3_large_rank_s555.npz"),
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
    # rank-transform each
    A_rank = np.column_stack([(rankdata(oofs[k]) - 1) / (len(y) - 1) for k in keys])
    A_raw  = np.column_stack([oofs[k] for k in keys])
    print(f"{len(keys)} bases")

    # NNLS on rank-space
    w_nnls, _ = nnls(A_rank, y)
    w_nnls = w_nnls / max(w_nnls.sum(), 1e-12)
    w_hc, s_hc = hill_climb(A_rank, y, w_nnls)
    print(f"  rank-simplex NNLS-start  Spearman {s_hc:+.4f}")
    best_w, best_s = w_hc.copy(), s_hc

    rng = np.random.default_rng(SEED)
    for trial in range(20):
        scores = np.array([sp(y, A_rank[:, i]) for i in range(A_rank.shape[1])])
        K = int(rng.integers(5, 15))
        topk = np.argsort(-scores)[:K]
        w0 = np.zeros(A_rank.shape[1])
        w0[topk] = rng.dirichlet(np.ones(K) * 2)
        w, s = hill_climb(A_rank, y, w0)
        if s > best_s:
            best_s = s; best_w = w.copy()
            print(f"  trial {trial+1}: new best {s:+.4f}")

    print(f"\n=== rank-simplex best Spearman {best_s:+.4f} ===")
    for i in np.argsort(-best_w)[:12]:
        if best_w[i] > 1e-3:
            print(f"  w({keys[i]:32s}) = {best_w[i]:+.4f}")

    # Now blend raw-simplex predictions with rank-simplex predictions
    sx_rank = A_rank @ best_w
    stk = np.load(f"{CACHE_DIR}/stack_plus.npz", allow_pickle=True)
    sx_raw = stk["simplex"].astype(np.float64)
    print(f"\nRaw simplex Spearman    {sp(y, sx_raw):+.4f}")
    print(f"Rank-simplex Spearman   {sp(y, sx_rank):+.4f}")
    for lam in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        blend = (1 - lam) * sx_raw + lam * sx_rank
        print(f"  λ(rank)={lam:<4}  Spearman {sp(y, blend):+.4f}")
    # rank-space blend
    sx_raw_r = (rankdata(sx_raw) - 1) / (len(y) - 1)
    sx_rnk_r = (rankdata(sx_rank) - 1) / (len(y) - 1)
    print("rank-space blend:")
    for lam in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        blend = (1 - lam) * sx_raw_r + lam * sx_rnk_r
        print(f"  λ={lam:<4}  Spearman {sp(y, blend):+.4f}")

    np.savez(f"{CACHE_DIR}/simplex_rank.npz",
             y=y, pred_rank=sx_rank, weights=best_w, keys=np.array(keys))
    print(f"\nsaved → {CACHE_DIR}/simplex_rank.npz")


if __name__ == "__main__":
    main()
