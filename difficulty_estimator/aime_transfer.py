"""
Zero-shot transfer test: train on FineProofs-SFT, predict on AIME 2026.
Validate against two ground-truth solve-rate arrays (gpt-oss-20B, Gemini 3 Flash).

Approach: use the embedding-Ridge models that topped the stack (single-model
honest Spearman ~0.59 on FineProofs). Refit each Ridge on the FULL FineProofs
training set (rather than OOF), then predict on AIME 2026 problems.

Higher predicted score = higher reward = easier. Expect POSITIVE Spearman with
solve-rate arrays.
"""

import gc
import os
import warnings

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
try:
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, "get_usable_length"):
        DynamicCache.get_usable_length = lambda s, n, l=0: s.get_seq_length(l)
except Exception: pass

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")

# Ground truth from user: AIME 2026 solve rates
SOLVE_GPT_OSS_20B = np.array([
    1.0, 1.0, 0.75, 0.25, 1.0, 1.0, 1.0, 1.0, 0.0, 0.25,
    0.25, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 0.25, 1.0, 0.75,
    0.25, 1.0, 0.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0,
])
SOLVE_GEMINI_3F_LOW = np.array([
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.75, 1.0, 0.0, 0.0,
    0.5, 0.75, 0.75, 1.0, 0.0, 1.0, 0.75, 0.25, 1.0, 1.0,
    1.0, 1.0, 0.25, 1.0, 1.0, 1.0, 0.75, 1.0, 0.0, 0.0,
])


def embed(model_id, texts, bs=4, max_len=512, prompt="", fp16=True):
    from transformers import AutoModel, AutoTokenizer
    print(f"  loading {model_id} ...")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModel.from_pretrained(
        model_id, trust_remote_code=True,
        torch_dtype=torch.float16 if fp16 else torch.float32,
    ).eval().to(DEVICE)
    all_emb = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = [prompt + t for t in texts[i:i+bs]]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to(DEVICE)
            out = mdl(**enc)
            h = out.last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            all_emb.append(pooled.float().cpu().numpy())
    del mdl; gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(all_emb).astype(np.float32)


def sp(a, b): return float(spearmanr(a, b).correlation)


def main():
    # Load FineProofs (train source) + AIME 2026 (target)
    fp = load_dataset("lm-provers/FineProofs-SFT", split="train").to_pandas()
    y_fp = fp["qwen3-4b-thinking-reward@128"].astype(np.float32).values
    texts_fp = fp["problem"].astype(str).tolist()

    aime = load_dataset("MathArena/aime_2026", split="train").to_pandas()
    aime = aime.sort_values("problem_idx").reset_index(drop=True)
    texts_ai = aime["problem"].astype(str).tolist()
    print(f"FineProofs n={len(texts_fp)}  AIME n={len(texts_ai)}")
    assert len(texts_ai) == 30 == len(SOLVE_GPT_OSS_20B)

    # Use the gte-Qwen2-7B embedding (our strongest). FineProofs is cached.
    MODEL = "Alibaba-NLP/gte-Qwen2-7B-instruct"
    TAG = "gte_qwen2_7b"
    PROMPT = ("Instruct: Assess the difficulty of the following math problem.\n"
              "Query: ")
    fp_cache = os.path.join(CACHE_DIR, f"emb__{MODEL.replace('/','_')}__{TAG}.npy")
    aime_cache = os.path.join(CACHE_DIR, f"emb__aime2026__{TAG}.npy")

    print(f"\n[1] FineProofs embedding (cached: {os.path.exists(fp_cache)})")
    E_fp = np.load(fp_cache).astype(np.float32)
    print(f"    {E_fp.shape}")

    print(f"\n[2] AIME 2026 embedding (cached: {os.path.exists(aime_cache)})")
    if os.path.exists(aime_cache):
        E_ai = np.load(aime_cache).astype(np.float32)
    else:
        E_ai = embed(MODEL, texts_ai, bs=4, prompt=PROMPT, fp16=True)
        np.save(aime_cache, E_ai)
    print(f"    {E_ai.shape}")

    # Normalize
    n = np.linalg.norm(E_fp, axis=1, keepdims=True); n[n<1e-8]=1; E_fp = E_fp/n
    n = np.linalg.norm(E_ai, axis=1, keepdims=True); n[n<1e-8]=1; E_ai = E_ai/n

    # Train Ridge on FULL FineProofs with MSE target and rank target
    print("\n[3] Fit on full FineProofs, predict on AIME 2026")
    for tgt, name in [(y_fp.astype(np.float64), "MSE"),
                      ((rankdata(y_fp, method="average")-1)/(len(y_fp)-1), "RANK")]:
        for a in [1.0, 2.0, 4.0, 8.0]:
            r = Ridge(alpha=a).fit(E_fp, tgt)
            pred = r.predict(E_ai)
            s_gpt = sp(pred, SOLVE_GPT_OSS_20B)
            s_gem = sp(pred, SOLVE_GEMINI_3F_LOW)
            print(f"  Ridge({name}) α={a:<4}  vs GPT-OSS-20B: {s_gpt:+.4f}   "
                  f"vs Gemini-3F-low: {s_gem:+.4f}")

    # Simple baselines using no model (length-based)
    print("\n[4] Baselines (length-only):")
    lens = np.array([len(t) for t in texts_ai], dtype=float)
    wcs  = np.array([len(t.split()) for t in texts_ai], dtype=float)
    digs = np.array([sum(c.isdigit() for c in t) for t in texts_ai], dtype=float)
    for name, arr in [("neg-char-len", -lens), ("neg-word-count", -wcs),
                      ("neg-digit-count", -digs)]:
        print(f"  {name:16s}  vs GPT: {sp(arr, SOLVE_GPT_OSS_20B):+.4f}   "
              f"vs Gem: {sp(arr, SOLVE_GEMINI_3F_LOW):+.4f}")

    # Sanity: the two arrays themselves correlate?
    print(f"\n[sanity] GPT-OSS vs Gemini solve-rate  Spearman "
          f"{sp(SOLVE_GPT_OSS_20B, SOLVE_GEMINI_3F_LOW):+.4f}")


if __name__ == "__main__":
    main()
