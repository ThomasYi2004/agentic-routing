"""
Honest evaluation: nested 5-fold CV on the meta-stack.

The per-base OOFs are already 5-fold (unbiased per-sample). But the simplex
weights and Ridge-α tuning in stack_plus.py are fit on ALL of y, then scored
on that same y — that's optimistic.

Here: for each of 5 outer folds, fit simplex / Ridge / NNLS / blend on the
other 4 folds of OOF samples, then predict on the held-out fold. Report
Spearman over the held-out predictions.
"""

import glob
import os

import numpy as np
from datasets import load_dataset
from scipy.optimize import nnls
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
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
        for _ in range(400):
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
    return w


def load_oofs(y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    df = load_dataset(DATASET, split="train").to_pandas()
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
        ("F11_r512s123",      "deberta_v3_large_rank512_s123.npz"),
        ("F12_ctx555",        "deberta_v3_large_ctx_s555.npz"),
        ("F13_ctx321",        "deberta_v3_large_ctx_s321_mse05.npz"),
        ("F14_r512s222",      "deberta_v3_large_rank512_s222.npz"),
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
                    "deberta_v3_large_oof.npz", "stack_plus.npz",
                    "nn_meta_oof.npz"}:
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
    return oofs


def main():
    df = load_dataset(DATASET, split="train").to_pandas()
    y = df[TARGET].astype(np.float32).values.astype(np.float64)
    oofs = load_oofs(y)
    # also identify ctx-prefix bases (they use category+source metadata)
    ctx_keys = {"F8_deberta_L_ctx", "F10_ctx333", "F12_ctx555", "F13_ctx321"}

    for label, drop in [("ALL bases (29)", set()),
                        ("problem-only (drop ctx FTs)", ctx_keys)]:
        keys = [k for k in oofs if k not in drop]
        A = np.column_stack([oofs[k] for k in keys])
        print(f"\n=== {label} — {len(keys)} bases ===")

        # In-sample (overfit) baseline
        w0, _ = nnls(A, y)
        w0 = w0 / max(w0.sum(), 1e-12)
        w_full = hill_climb(A, y, w0)
        print(f"  in-sample simplex     Spearman {sp(y, A @ w_full):+.4f}  (optimistic)")

        # Nested CV: 5 outer folds for the META
        outer = KFold(n_splits=5, shuffle=True, random_state=SEED + 1)
        ho_pred_simplex = np.zeros(len(y))
        ho_pred_ridge   = np.zeros(len(y))
        ho_pred_ridgerk = np.zeros(len(y))
        ho_pred_simovr  = np.zeros(len(y))

        for tr, vl in outer.split(range(len(y))):
            A_tr, A_vl = A[tr], A[vl]; y_tr = y[tr]
            # (a) simplex on tr only
            w0_t, _ = nnls(A_tr, y_tr)
            w0_t = w0_t / max(w0_t.sum(), 1e-12)
            w_t = hill_climb(A_tr, y_tr, w0_t)
            ho_pred_simplex[vl] = A_vl @ w_t
            # (b) Ridge on A (best α chosen on tr)
            best_a, best_s = None, -1
            for a in [0.5, 1, 2, 4, 8, 16, 32, 64]:
                # inner CV on tr to pick α fairly
                kf_in = KFold(n_splits=3, shuffle=True, random_state=123)
                pr = np.zeros(len(tr))
                for itr, ivl in kf_in.split(tr):
                    pr[ivl] = Ridge(alpha=a).fit(A_tr[itr], y_tr[itr]).predict(A_tr[ivl])
                s = sp(y_tr, pr)
                if s > best_s: best_s, best_a = s, a
            r = Ridge(alpha=best_a).fit(A_tr, y_tr)
            ho_pred_ridge[vl] = r.predict(A_vl)
            # (c) Ridge on [A, rank(A)]
            Ar_tr = np.column_stack([A_tr,
                np.column_stack([rankdata(A_tr[:, i]) / len(tr) for i in range(A_tr.shape[1])])])
            Ar_vl = np.column_stack([A_vl,
                np.column_stack([rankdata(A_vl[:, i]) / len(vl) for i in range(A_vl.shape[1])])])
            best_a2, best_s2 = None, -1
            for a in [0.5, 1, 2, 4, 8, 16, 32, 64]:
                kf_in = KFold(n_splits=3, shuffle=True, random_state=123)
                pr = np.zeros(len(tr))
                for itr, ivl in kf_in.split(tr):
                    pr[ivl] = Ridge(alpha=a).fit(Ar_tr[itr], y_tr[itr]).predict(Ar_tr[ivl])
                s = sp(y_tr, pr)
                if s > best_s2: best_s2, best_a2 = s, a
            r2 = Ridge(alpha=best_a2).fit(Ar_tr, y_tr)
            ho_pred_ridgerk[vl] = r2.predict(Ar_vl)
            # (d) simplex-over-stacks (on tr only)
            stacks_tr = np.column_stack([A_tr @ w_t,
                                         r.predict(A_tr),
                                         r2.predict(Ar_tr)])
            stacks_vl = np.column_stack([A_vl @ w_t,
                                         r.predict(A_vl),
                                         r2.predict(Ar_vl)])
            w_meta = np.ones(3) / 3
            w_meta = hill_climb(stacks_tr, y_tr, w_meta)
            ho_pred_simovr[vl] = stacks_vl @ w_meta

        print(f"  nested simplex        Spearman {sp(y, ho_pred_simplex):+.4f}")
        print(f"  nested Ridge          Spearman {sp(y, ho_pred_ridge):+.4f}")
        print(f"  nested Ridge+rank     Spearman {sp(y, ho_pred_ridgerk):+.4f}")
        print(f"  nested simplex-meta   Spearman {sp(y, ho_pred_simovr):+.4f}")


if __name__ == "__main__":
    main()
