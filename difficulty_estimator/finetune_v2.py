"""
Parameterised 5-fold fine-tune with epoch-averaged OOF predictions.

Changes from finetune_deberta.py:
 - no internal val split / best-checkpoint selection (that was noisy on small
   folds and cost fold-3 / fold-5 quality);
 - instead, predict on the outer-val fold at the end of EACH epoch and return
   the mean of the last `AVG_EPOCHS` epochs → acts like mini-SWA in output
   space, much more robust to picking a bad checkpoint.

Usage:
  python finetune_v2.py --model microsoft/deberta-v3-large --seed 123 \\
                        --epochs 4 --avg-epochs 3 --max-len 320 --bs 8 \\
                        --out deberta_v3_large_seed123.npz
"""

import argparse
import gc
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

warnings.filterwarnings("ignore")

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def logit(y, eps=1e-3):
    y = np.clip(y, eps, 1 - eps)
    return np.log(y / (1 - y))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class TextDS(Dataset):
    def __init__(self, texts, y, tok, max_len):
        self.texts, self.y, self.tok, self.max_len = texts, y, tok, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                       padding=False, return_tensors=None)
        return {"input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "label": float(self.y[i])}


def collate(batch, pad_id):
    m = max(len(b["input_ids"]) for b in batch)
    ids, am, lab = [], [], []
    for b in batch:
        pad = m - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        am.append(b["attention_mask"] + [0] * pad)
        lab.append(b["label"])
    return {"input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(am, dtype=torch.long),
            "label": torch.tensor(lab, dtype=torch.float32)}


class RegHead(nn.Module):
    def __init__(self, model_name, dropout=0.1):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model_name)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h, 1)

    def forward(self, input_ids, attention_mask):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(self.drop(pooled)).squeeze(-1)


def seed_all(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_fold(train_texts, train_y, val_texts, val_y, tok, pad_id, cfg, *,
                   fold_tag):
    seed_all(cfg.seed + hash(fold_tag) % 1000)
    model = RegHead(cfg.model, dropout=cfg.dropout).to(DEVICE)
    tr_ds = TextDS(train_texts, logit(train_y), tok, cfg.max_len)
    vl_ds = TextDS(val_texts,   val_y,         tok, cfg.max_len)
    tr_ld = DataLoader(tr_ds, batch_size=cfg.bs, shuffle=True,
                       collate_fn=lambda b: collate(b, pad_id),
                       num_workers=2, pin_memory=True)
    vl_ld = DataLoader(vl_ds, batch_size=cfg.bs * 2, shuffle=False,
                       collate_fn=lambda b: collate(b, pad_id),
                       num_workers=2, pin_memory=True)

    no_decay = {"bias", "LayerNorm.weight"}
    grouped = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": cfg.wd},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(grouped, lr=cfg.lr)
    total_steps = cfg.epochs * len(tr_ld)
    sched = get_linear_schedule_with_warmup(
        opt, int(cfg.warmup_frac * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda")
    mse = nn.MSELoss()

    def predict(loader):
        model.eval()
        out = []
        with torch.no_grad():
            for batch in loader:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    z = model(batch["input_ids"].to(DEVICE, non_blocking=True),
                              batch["attention_mask"].to(DEVICE, non_blocking=True))
                out.append(z.float().cpu().numpy())
        return np.concatenate(out)

    epoch_preds = []
    for ep in range(cfg.epochs):
        model.train()
        t0 = time.time(); running = 0.0
        for step, batch in enumerate(tr_ld, 1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z = model(batch["input_ids"].to(DEVICE, non_blocking=True),
                          batch["attention_mask"].to(DEVICE, non_blocking=True))
                loss = mse(z, batch["label"].to(DEVICE, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            running += loss.item()
            if step % cfg.log_every == 0:
                print(f"    [{fold_tag}] ep{ep+1} step {step}/{len(tr_ld)} "
                      f"loss {running/cfg.log_every:.4f}")
                running = 0.0
        pred = sigmoid(predict(vl_ld))
        sp = float(spearmanr(val_y, pred).correlation)
        epoch_preds.append(pred)
        avg_so_far = np.mean(epoch_preds[-cfg.avg_epochs:], axis=0)
        sp_avg = float(spearmanr(val_y, avg_so_far).correlation)
        print(f"    [{fold_tag}] ep{ep+1} done (epoch time {time.time()-t0:.1f}s) "
              f"| val Spearman ep={sp:+.4f}  avg-last-{min(ep+1, cfg.avg_epochs)}={sp_avg:+.4f}")

    final = np.mean(epoch_preds[-cfg.avg_epochs:], axis=0)
    del model; gc.collect(); torch.cuda.empty_cache()
    return final, epoch_preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--avg-epochs", type=int, default=3,
                    help="average predictions from last N epochs")
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--out", required=True)
    cfg = ap.parse_args()

    print(f"Device: {DEVICE} | model={cfg.model} seed={cfg.seed} "
          f"epochs={cfg.epochs} avg-last={cfg.avg_epochs} "
          f"max_len={cfg.max_len} bs={cfg.bs} lr={cfg.lr}")

    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].astype(np.float32).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)  # fixed split
    tok = AutoTokenizer.from_pretrained(cfg.model, use_fast=True)
    pad_id = tok.pad_token_id

    oof = np.zeros(len(y), dtype=np.float64)
    per_fold = []
    for f, (tr, vl) in enumerate(kf.split(range(len(y)))):
        print(f"\n── Fold {f+1}/{N_SPLITS} (train={len(tr)}, val={len(vl)}) ──")
        tr_texts = [texts[i] for i in tr]
        vl_texts = [texts[i] for i in vl]
        pred, _ = train_one_fold(tr_texts, y[tr], vl_texts, y[vl],
                                 tok, pad_id, cfg, fold_tag=f"f{f+1}")
        oof[vl] = pred
        sp_fold = float(spearmanr(y[vl], pred).correlation)
        per_fold.append(sp_fold)
        print(f"  fold {f+1} Spearman (avg-last-{cfg.avg_epochs}) = {sp_fold:+.4f}")

    overall = float(spearmanr(y, oof).correlation)
    print(f"\nOOF Spearman = {overall:+.4f}  "
          f"(folds {np.array(per_fold).round(4).tolist()}, "
          f"mean {np.mean(per_fold):+.4f} ± {np.std(per_fold):.4f})")
    out_path = os.path.join(CACHE_DIR, cfg.out)
    np.savez(out_path, y=y, oof=oof, per_fold=np.array(per_fold),
             meta=dict(model=cfg.model, seed=cfg.seed, epochs=cfg.epochs,
                       avg_epochs=cfg.avg_epochs, lr=cfg.lr, bs=cfg.bs,
                       max_len=cfg.max_len))
    print(f"  saved → {out_path}")


if __name__ == "__main__":
    main()
