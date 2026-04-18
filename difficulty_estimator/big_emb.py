"""
Embed with a modern SOTA embedding model and compute Ridge CV OOF.

Default: Alibaba-NLP/gte-Qwen2-1.5B-instruct  (MTEB top, 2024, ~3GB)
Saves OOF to .cache/<tag>_oof.npz for stack_final.py to pick up.
"""

import argparse
import gc
import os
import time
import warnings

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

# Newer transformers renamed `get_usable_length` → `get_seq_length`.
# Alibaba's custom gte-Qwen2 modeling code still calls the old name, so we
# re-add it as an alias before loading the model.
try:
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, "get_usable_length"):
        def _gul(self, new_seq_length, layer_idx=0):
            return self.get_seq_length(layer_idx)
        DynamicCache.get_usable_length = _gul
except Exception:
    pass

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
N_SPLITS = 5
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def embed(model_id, texts, bs=8, max_len=512, prompt="query: ",
          gpu_mem_fp16=True):
    from transformers import AutoModel, AutoTokenizer
    print(f"  loading {model_id} ...")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModel.from_pretrained(
        model_id, trust_remote_code=True,
        torch_dtype=torch.float16 if gpu_mem_fp16 else torch.float32)
    mdl.eval().to(DEVICE)
    all_emb = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = [prompt + t for t in texts[i:i+bs]]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to(DEVICE)
            out = mdl(**enc)
            h = out.last_hidden_state
            # mean pool weighted by attention mask
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            all_emb.append(pooled.float().cpu().numpy())
            if (i // bs) % 20 == 0:
                print(f"    {i}/{len(texts)}  ({time.time()-t0:.1f}s)")
    emb = np.concatenate(all_emb)
    print(f"  done: {emb.shape}  ({time.time()-t0:.1f}s)")
    del mdl; gc.collect(); torch.cuda.empty_cache()
    return emb.astype(np.float32)


def cv_ridge(X, y, kf, alpha=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        oof[vl] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[vl])
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Alibaba-NLP/gte-Qwen2-1.5B-instruct")
    ap.add_argument("--tag",   default="gte_qwen2_1_5b")
    ap.add_argument("--bs",    type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--prompt", default="Instruct: Assess the difficulty of "
                                        "the following math problem.\nQuery: ")
    cfg = ap.parse_args()

    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].astype(np.float32).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    safe = cfg.model.replace("/", "_")
    emb_path = os.path.join(CACHE_DIR, f"emb__{safe}__{cfg.tag}.npy")
    if os.path.exists(emb_path):
        print(f"[cache] {emb_path}")
        E = np.load(emb_path)
    else:
        print(f"[embed] {cfg.model}")
        E = embed(cfg.model, texts, bs=cfg.bs, max_len=cfg.max_len,
                  prompt=cfg.prompt)
        np.save(emb_path, E)

    print(f"\nE shape = {E.shape}")
    # Ridge α scan
    best = (-1, None, None)
    for a in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
        oof = cv_ridge(E, y, kf, alpha=a)
        sp = float(spearmanr(y, oof).correlation)
        mae = mean_absolute_error(y, oof)
        print(f"  Ridge α={a:<5.1f}  Spearman {sp:+.4f}  MAE {mae:.3f}")
        if sp > best[0]:
            best = (sp, a, oof)

    sp, a, oof = best
    print(f"\n  best: α={a}  Spearman {sp:+.4f}")
    out = os.path.join(CACHE_DIR, f"{cfg.tag}_oof.npz")
    np.savez(out, y=y, oof=oof, best_alpha=a, emb_model=cfg.model)
    print(f"  saved → {out}")


if __name__ == "__main__":
    main()
