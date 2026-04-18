"""
Small MLP head on top of frozen gte-Qwen2-7B embedding with MSE+rank loss.
Extracts non-linear patterns from the best-single embedding.
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def logit(y, eps=1e-3):
    y = np.clip(y, eps, 1 - eps)
    return np.log(y / (1 - y))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class MLP(nn.Module):
    def __init__(self, d_in, d_hid=512, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hid, d_hid // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hid // 2, 1),
        )

    def forward(self, x): return self.net(x).squeeze(-1)


def pairwise_rank_loss(pred, y_raw, min_gap=0.05):
    diff = pred.unsqueeze(0) - pred.unsqueeze(1)
    y_diff = y_raw.unsqueeze(0) - y_raw.unsqueeze(1)
    mask = y_diff > min_gap
    if mask.sum() == 0:
        return pred.new_tensor(0.0)
    target = torch.ones_like(diff)
    loss = F.binary_cross_entropy_with_logits(diff, target, reduction="none")
    return loss[mask].mean()


def train_fold(Xtr, ytr, Xvl, yvl, epochs=60, bs=256, lr=3e-4,
               d_hid=512, dropout=0.2, wd=0.01,
               alpha_mse=0.3, alpha_rank=1.0, seed=42):
    torch.manual_seed(seed)
    ytr_r = torch.from_numpy(logit(ytr)).float()
    ytr_raw = torch.from_numpy(ytr).float()
    Xtr = torch.from_numpy(Xtr).float()
    Xvl = torch.from_numpy(Xvl).float()

    model = MLP(Xtr.shape[1], d_hid=d_hid, dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ds = TensorDataset(Xtr, ytr_r, ytr_raw)
    ld = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)
    epoch_preds = []
    for ep in range(epochs):
        model.train()
        for x, yr, yraw in ld:
            x = x.to(DEVICE); yr = yr.to(DEVICE); yraw = yraw.to(DEVICE)
            z = model(x)
            lm = F.mse_loss(z, yr)
            lr_ = pairwise_rank_loss(z, yraw)
            loss = alpha_mse * lm + alpha_rank * lr_
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep >= epochs - 10:  # collect last 10 epochs
            model.eval()
            with torch.no_grad():
                p = sigmoid(model(Xvl.to(DEVICE)).cpu().numpy())
            epoch_preds.append(p)
    return np.mean(epoch_preds, axis=0)


def main():
    df = load_dataset(DATASET, split="train").to_pandas()
    y = df[TARGET].astype(np.float32).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    import glob, sys
    which = sys.argv[1] if len(sys.argv) > 1 else "qwen2_7b"
    if which == "qwen2_7b":
        E = np.load(f"{CACHE_DIR}/emb__Alibaba-NLP_gte-Qwen2-7B-instruct__gte_qwen2_7b.npy")
        tag = "nn_on_qwen2_7b"
    elif which == "mega":
        parts = []
        for p in sorted(glob.glob(f"{CACHE_DIR}/emb__*.npy")):
            base = os.path.basename(p)
            if any(x in base for x in ["first60","kwonly","lenonly",
                                        "nodigits","nolatex","shuffle"]):
                continue
            E_ = np.load(p)
            if E_.shape[0] != len(y): continue
            norm = np.linalg.norm(E_, axis=1, keepdims=True); norm[norm<1e-8]=1
            parts.append(E_ / norm)
        E = np.concatenate(parts, axis=1)
        tag = "nn_on_mega"
    n = np.linalg.norm(E, axis=1, keepdims=True); n[n < 1e-8] = 1
    E = (E / n).astype(np.float32)
    print(f"E shape = {E.shape}  tag={tag}")

    oof = np.zeros(len(y), dtype=np.float64)
    for f, (tr, vl) in enumerate(kf.split(range(len(y)))):
        t0 = time.time()
        p = train_fold(E[tr], y[tr], E[vl], y[vl],
                       epochs=80, bs=256, lr=3e-4,
                       d_hid=512, dropout=0.3, wd=0.01,
                       alpha_mse=0.3, alpha_rank=1.0,
                       seed=SEED + f)
        oof[vl] = p
        sp_fold = float(spearmanr(y[vl], p).correlation)
        print(f"  fold {f+1}/{N_SPLITS}  Spearman {sp_fold:+.4f}  ({time.time()-t0:.1f}s)")

    overall = float(spearmanr(y, oof).correlation)
    print(f"\nOOF Spearman = {overall:+.4f}  MAE {mean_absolute_error(y, oof):.3f}")
    out = f"{CACHE_DIR}/{tag}_oof.npz"
    np.savez(out, y=y, oof=oof)
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
