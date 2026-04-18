"""
Small MLP meta on OOFs with pairwise rank loss.
Runs on CPU — all GPUs busy with fine-tunes.
"""

import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import KFold

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
SEED = 42
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
DEVICE = "cpu"  # GPUs busy


def sp(a, b): return float(spearmanr(a, b).correlation)


def logit(y, eps=1e-3):
    y = np.clip(y, eps, 1 - eps)
    return np.log(y / (1 - y))


class MetaMLP(nn.Module):
    def __init__(self, d_in, d_hid=32, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hid, d_hid // 2), nn.GELU(),
            nn.Linear(d_hid // 2, 1),
        )
    def forward(self, x): return self.net(x).squeeze(-1)


def pair_rank(pred, y_raw, min_gap=0.05):
    diff = pred.unsqueeze(0) - pred.unsqueeze(1)
    ydf = y_raw.unsqueeze(0) - y_raw.unsqueeze(1)
    mask = ydf > min_gap
    if mask.sum() == 0: return pred.new_tensor(0.0)
    target = torch.ones_like(diff)
    loss = F.binary_cross_entropy_with_logits(diff, target, reduction="none")
    return loss[mask].mean()


def train_meta(Xtr, ytr, Xvl, epochs=200, bs=256, lr=3e-3, d_hid=32,
               dropout=0.3, wd=1e-2, alpha_mse=0.3, alpha_rank=1.0, seed=42):
    torch.manual_seed(seed)
    Xtr_t = torch.from_numpy(Xtr).float()
    Xvl_t = torch.from_numpy(Xvl).float()
    ytr_r = torch.from_numpy(logit(ytr)).float()
    ytr_raw = torch.from_numpy(ytr).float()
    model = MetaMLP(Xtr.shape[1], d_hid=d_hid, dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    last_preds = []
    from torch.utils.data import DataLoader, TensorDataset
    ds = TensorDataset(Xtr_t, ytr_r, ytr_raw)
    ld = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False)
    for ep in range(epochs):
        model.train()
        for x, yr, yraw in ld:
            z = model(x)
            lm = F.mse_loss(z, yr)
            lr_ = pair_rank(z, yraw)
            loss = alpha_mse * lm + alpha_rank * lr_
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep >= epochs - 20:
            model.eval()
            with torch.no_grad():
                last_preds.append(model(Xvl_t).numpy())
    return np.mean(last_preds, axis=0)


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
    # include rank-transformed
    X_raw = np.column_stack([oofs[k] for k in keys]).astype(np.float32)
    X_rank = np.column_stack([(rankdata(oofs[k])-1)/(len(y)-1) for k in keys]).astype(np.float32)
    X_all = np.concatenate([X_raw, X_rank], axis=1)
    print(f"bases={len(keys)}  X_all={X_all.shape}")

    # Ensemble predictions over 3 seeds
    oof_nn = np.zeros(len(y), dtype=np.float64)
    n_seeds = 3
    for seed in [42, 123, 777]:
        o = np.zeros(len(y), dtype=np.float64)
        for f, (tr, vl) in enumerate(kf.split(range(len(y)))):
            p = train_meta(X_all[tr], y[tr], X_all[vl],
                           epochs=200, d_hid=48, dropout=0.3, wd=1e-2,
                           seed=seed + f)
            o[vl] = 1.0 / (1.0 + np.exp(-p))
        s = sp(y, o)
        print(f"  NN-meta seed={seed} Spearman {s:+.4f}")
        oof_nn += o / n_seeds

    s = sp(y, oof_nn)
    print(f"\n  NN-meta ENSEMBLE Spearman {s:+.4f}")

    stk = np.load(f"{CACHE_DIR}/stack_plus.npz", allow_pickle=True)
    sx = stk["simplex"].astype(np.float64)
    print(f"  simplex alone  {sp(y, sx):+.4f}")
    # blend
    best_blend = -1; best_lam = None
    for lam in np.arange(0.0, 1.01, 0.05):
        b = (1 - lam) * sx + lam * oof_nn
        s = sp(y, b)
        if s > best_blend: best_blend = s; best_lam = lam
    print(f"  best blend λ(nn)={best_lam:.2f} Spearman {best_blend:+.4f}")
    # rank-space blend
    sx_r = (rankdata(sx) - 1) / (len(y) - 1)
    nn_r = (rankdata(oof_nn) - 1) / (len(y) - 1)
    best_blend_r = -1; best_lam_r = None
    for lam in np.arange(0.0, 1.01, 0.05):
        b = (1 - lam) * sx_r + lam * nn_r
        s = sp(y, b)
        if s > best_blend_r: best_blend_r = s; best_lam_r = lam
    print(f"  rank-space best blend λ={best_lam_r:.2f} Spearman {best_blend_r:+.4f}")

    np.savez(f"{CACHE_DIR}/nn_meta_oof.npz", y=y, oof=oof_nn)
    print(f"\nsaved → {CACHE_DIR}/nn_meta_oof.npz")


if __name__ == "__main__":
    main()
