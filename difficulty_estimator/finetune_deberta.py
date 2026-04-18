"""
5-fold OOF fine-tuning of DeBERTa-v3-large as a regression head for
`qwen3-4b-thinking-reward@128` on the FineProofs-SFT `problem` text.

- Target is in [0, 1]; we apply a logit transform (with small clip) before MSE
  to stretch the tails, then invert before evaluation. Empirically this is a
  bit more stable than raw MSE for clipped rewards.
- Uses a small early-stopping budget: we train up to N_EPOCHS with a held-out
  10% of the train fold as internal val; best-by-Spearman checkpoint → predict
  on the outer val fold → OOF.
"""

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
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

warnings.filterwarnings("ignore")

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
SEED = 42
N_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = os.environ.get("FT_MODEL", "microsoft/deberta-v3-large")
MAX_LEN = int(os.environ.get("FT_MAX_LEN", "320"))
BATCH_SIZE = int(os.environ.get("FT_BS", "8"))
N_EPOCHS = int(os.environ.get("FT_EPOCHS", "4"))
LR = float(os.environ.get("FT_LR", "1e-5"))
WEIGHT_DECAY = 0.01
WARMUP_FRAC = 0.06
DROPOUT = 0.1
GRAD_CLIP = 1.0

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
        enc = self.tok(
            self.texts[i], truncation=True, max_length=self.max_len,
            padding=False, return_tensors=None,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": float(self.y[i]),
        }


def collate(batch, pad_id):
    max_len = max(len(b["input_ids"]) for b in batch)
    ids, am, lab = [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        am.append(b["attention_mask"] + [0] * pad)
        lab.append(b["label"])
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(am, dtype=torch.long),
        "label": torch.tensor(lab, dtype=torch.float32),
    }


class RegHead(nn.Module):
    def __init__(self, model_name, dropout=0.1):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model_name)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h, 1)

    def forward(self, input_ids, attention_mask):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
        # mean-pool over non-pad tokens
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(self.drop(pooled)).squeeze(-1)


def train_one_fold(train_texts, train_y, val_texts, val_y, tok, pad_id, *,
                   tag: str, log_every: int = 100):
    model = RegHead(MODEL_NAME, dropout=DROPOUT).to(DEVICE)
    # internal val for early stopping on Spearman
    tr_t, iv_t, tr_y, iv_y = train_test_split(
        train_texts, train_y, test_size=0.1, random_state=SEED
    )
    tr_y_t = torch.tensor(logit(tr_y), dtype=torch.float32)  # transformed target

    tr_ds = TextDS(tr_t, logit(tr_y), tok, MAX_LEN)
    iv_ds = TextDS(iv_t, iv_y, tok, MAX_LEN)
    vl_ds = TextDS(val_texts, val_y, tok, MAX_LEN)

    tr_ld = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,
                       collate_fn=lambda b: collate(b, pad_id), num_workers=2,
                       pin_memory=True)
    iv_ld = DataLoader(iv_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
                       collate_fn=lambda b: collate(b, pad_id), num_workers=2,
                       pin_memory=True)
    vl_ld = DataLoader(vl_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
                       collate_fn=lambda b: collate(b, pad_id), num_workers=2,
                       pin_memory=True)

    no_decay = {"bias", "LayerNorm.weight"}
    grouped = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(grouped, lr=LR)
    total_steps = N_EPOCHS * len(tr_ld)
    sched = get_linear_schedule_with_warmup(
        opt, int(WARMUP_FRAC * total_steps), total_steps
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

    best_iv_sp = -2.0
    best_val_pred = None
    step = 0
    for ep in range(N_EPOCHS):
        model.train()
        t0 = time.time()
        running = 0.0
        for batch in tr_ld:
            step += 1
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z = model(batch["input_ids"].to(DEVICE, non_blocking=True),
                          batch["attention_mask"].to(DEVICE, non_blocking=True))
                loss = mse(z, batch["label"].to(DEVICE, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt); scaler.update(); sched.step()
            running += loss.item()
            if step % log_every == 0:
                print(f"    [{tag}] epoch {ep+1} step {step} "
                      f"loss {running/log_every:.4f}")
                running = 0.0
        # end-of-epoch eval on internal val (in y-space for Spearman)
        iv_pred = sigmoid(predict(iv_ld))
        sp_iv = float(spearmanr(iv_y, iv_pred).correlation)
        print(f"    [{tag}] epoch {ep+1} done | internal-val Spearman={sp_iv:+.4f} "
              f"| epoch time {time.time()-t0:.1f}s")
        if sp_iv > best_iv_sp:
            best_iv_sp = sp_iv
            best_val_pred = sigmoid(predict(vl_ld))
            print(f"    [{tag}] ↑ new best internal-val ({sp_iv:+.4f}); "
                  f"outer-val Spearman={float(spearmanr(val_y, best_val_pred).correlation):+.4f}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return best_val_pred, best_iv_sp


def main():
    print(f"Device: {DEVICE} | model: {MODEL_NAME} | max_len={MAX_LEN} "
          f"bs={BATCH_SIZE} epochs={N_EPOCHS} lr={LR}")
    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].astype(np.float32).values
    print(f"  N = {len(df)}")

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    pad_id = tok.pad_token_id

    oof = np.zeros(len(y), dtype=np.float64)
    per_fold = []
    for f, (tr_idx, vl_idx) in enumerate(kf.split(range(len(y)))):
        print(f"\n── Fold {f+1}/{N_SPLITS} "
              f"(train={len(tr_idx)}, val={len(vl_idx)}) ──")
        tr_texts = [texts[i] for i in tr_idx]
        vl_texts = [texts[i] for i in vl_idx]
        pred, iv = train_one_fold(
            tr_texts, y[tr_idx], vl_texts, y[vl_idx],
            tok, pad_id, tag=f"fold{f+1}",
        )
        oof[vl_idx] = pred
        sp_fold = float(spearmanr(y[vl_idx], pred).correlation)
        per_fold.append(sp_fold)
        print(f"  fold {f+1} Spearman = {sp_fold:+.4f}  (internal-val {iv:+.4f})")

    overall = float(spearmanr(y, oof).correlation)
    print(f"\nDeBERTa-v3-large OOF Spearman = {overall:+.4f}")
    print(f"  per-fold: {np.array(per_fold).round(4).tolist()} "
          f"(mean {np.mean(per_fold):+.4f} ± {np.std(per_fold):.4f})")

    out_path = os.path.join(CACHE_DIR, "deberta_v3_large_oof.npz")
    np.savez(out_path, y=y, oof=oof, per_fold=np.array(per_fold))
    print(f"  saved → {out_path}")


if __name__ == "__main__":
    main()
