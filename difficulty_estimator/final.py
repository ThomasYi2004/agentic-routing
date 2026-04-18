"""
Final comparison: predict `qwen3-4b-thinking-reward@128` from math problem text.

Everything below is evaluated on the SAME 5-fold CV split so the numbers are
directly comparable. We report Spearman (rank-correlation — the quantity we
actually care about for difficulty ordering), Pearson, and MAE.

Baselines (check whether anything beyond trivial signals helps):
  B0  Global mean
  B1  Predict the training-fold mean of `category`
  B2  Predict the training-fold mean of `source`
  B3  Predict category-mean + source-mean blend
  B4  Handcrafted length/char features + Ridge
  B5  Length/char features + GradientBoosting
  B6  TF-IDF(word+char) + Ridge

Improvements (real learners over text):
  M1  bge-large embeddings + Ridge
  M2  gte-large embeddings + Ridge
  M3  e5-large-v2 embeddings + Ridge
  M4  concat(bge,gte,e5) + Ridge
  M5  concat(bge,gte,e5) + XGBoost (GPU)
  M6  concat(bge,gte,e5) + Ridge on rank(y)
  M7  Ridge stack over {B6, M1..M3, M5, M6}  ← final model
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.sparse import hstack as sparse_hstack
from scipy.stats import rankdata, spearmanr, pearsonr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
SEED = 42
N_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)

VALID_CATEGORIES = {"Number Theory", "Geometry", "Combinatorics", "Algebra",
                    "Inequalities", "Calculus"}


def clean_category(raw: str) -> str:
    s = str(raw).split("\n")[0].strip()[:30]
    return s if s in VALID_CATEGORIES else "Other"


def metrics(y, pred):
    return {
        "spearman": float(spearmanr(y, pred).correlation),
        "pearson": float(pearsonr(y, pred)[0]),
        "mae": float(mean_absolute_error(y, pred)),
    }


def length_feats(texts):
    out = []
    for t in texts:
        ws = t.split()
        out.append([
            len(t),                                   # chars
            len(ws),                                  # words
            np.mean([len(w) for w in ws]) if ws else 0.0,
            t.count("$"), t.count("\\"),
            t.count("="), t.count("+"), t.count("-"),
            t.count("\n"),
            sum(c.isdigit() for c in t),
            sum(c.isupper() for c in t),
            t.lower().count("prove"),
            t.lower().count("find"),
            t.lower().count("show"),
        ])
    return np.asarray(out, dtype=np.float32)


def encode_cached(model_id, texts, tag="orig", bs=32, prefix=""):
    safe = model_id.replace("/", "_")
    path = os.path.join(CACHE_DIR, f"emb__{safe}__{tag}.npy")
    if os.path.exists(path):
        arr = np.load(path)
        if len(arr) == len(texts):
            print(f"  [cache] {model_id} → {arr.shape}")
            return arr.astype(np.float32)
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    m = SentenceTransformer(model_id, device=DEVICE)
    inp = [prefix + t for t in texts] if prefix else texts
    emb = m.encode(inp, batch_size=bs, show_progress_bar=False,
                   normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    np.save(path, emb)
    print(f"  [encode] {model_id} → {emb.shape}  ({time.time()-t0:.1f}s)")
    del m
    torch.cuda.empty_cache()
    return emb


# ────────────────────────── CV drivers ──────────────────────────
def cv_fit_predict(fit_predict_fn, X, y, kf):
    """`fit_predict_fn(Xtr, ytr, Xvl)` → pred. Returns OOF vector."""
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        Xtr = X[tr] if hasattr(X, "__getitem__") else [X[i] for i in tr]
        Xvl = X[vl] if hasattr(X, "__getitem__") else [X[i] for i in vl]
        oof[vl] = fit_predict_fn(Xtr, y[tr], Xvl)
    return oof


def cv_cat_mean(cat, y, kf):
    """Leave-fold-out mean target per category (fall back to global mean)."""
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        g = pd.Series(y[tr]).groupby(pd.Series(cat[tr])).mean()
        global_mean = y[tr].mean()
        oof[vl] = np.asarray([g.get(c, global_mean) for c in cat[vl]])
    return oof


def cv_two_cat_blend(c1, c2, y, kf):
    """0.5 * cat1-mean + 0.5 * cat2-mean, both computed in-fold."""
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        g1 = pd.Series(y[tr]).groupby(pd.Series(c1[tr])).mean()
        g2 = pd.Series(y[tr]).groupby(pd.Series(c2[tr])).mean()
        gm = y[tr].mean()
        p1 = np.asarray([g1.get(c, gm) for c in c1[vl]])
        p2 = np.asarray([g2.get(c, gm) for c in c2[vl]])
        oof[vl] = 0.5 * p1 + 0.5 * p2
    return oof


# ────────────────────────── main ──────────────────────────
def main():
    print(f"Device: {DEVICE}")
    print(f"Loading {DATASET} ...")
    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].astype(np.float32).values
    cat = df["category"].fillna("Other").astype(str).apply(clean_category).values
    src = df["source"].fillna("other").astype(str).values
    print(f"  N = {len(df)} | y mean {y.mean():.3f} std {y.std():.3f}")
    print(f"  categories: {pd.Series(cat).value_counts().to_dict()}")
    print(f"  sources: {pd.Series(src).value_counts().to_dict()}")

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    results = []        # list of dicts with name / metrics
    oof_store = {}      # name → OOF pred vector

    def record(name, oof):
        m = metrics(y, oof)
        results.append({"name": name, **m})
        oof_store[name] = oof
        print(f"  {name:48s} | Spearman {m['spearman']:+.4f} | "
              f"Pearson {m['pearson']:+.4f} | MAE {m['mae']:.3f}")

    # ── Baselines ──
    print("\n=== Baselines ===")
    # B0 global mean
    oof = np.zeros(len(y))
    for tr, vl in kf.split(range(len(y))):
        oof[vl] = y[tr].mean()
    record("B0 global mean", oof)

    record("B1 category-mean target", cv_cat_mean(cat, y, kf))
    record("B2 source-mean target",   cv_cat_mean(src, y, kf))
    record("B3 0.5·cat + 0.5·src mean", cv_two_cat_blend(cat, src, y, kf))

    # B4 handcrafted features + Ridge
    L = length_feats(texts)
    mu, sd = L.mean(0), L.std(0) + 1e-6
    L = (L - mu) / sd

    def ridge_dense(Xtr, ytr, Xvl, alpha=1.0):
        return Ridge(alpha=alpha).fit(Xtr, ytr).predict(Xvl)

    record("B4 length feats + Ridge",
           cv_fit_predict(lambda a, b, c: ridge_dense(a, b, c, alpha=1.0), L, y, kf))

    def gbm_dense(Xtr, ytr, Xvl):
        return GradientBoostingRegressor(
            n_estimators=400, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=SEED
        ).fit(Xtr, ytr).predict(Xvl)

    record("B5 length feats + GradientBoosting",
           cv_fit_predict(gbm_dense, L, y, kf))

    # B6 TF-IDF word + char ⇒ Ridge
    print("\n  building TF-IDF (word+char) ...")
    t0 = time.time()
    tfw = TfidfVectorizer(ngram_range=(1, 2), max_features=20000,
                          sublinear_tf=True, min_df=2, max_df=0.95)
    tfc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000,
                          sublinear_tf=True, min_df=2, max_df=0.95)
    Xw = tfw.fit_transform(texts); Xc = tfc.fit_transform(texts)
    X_tfidf = sparse_hstack([Xw, Xc]).tocsr()
    print(f"  TF-IDF shape {X_tfidf.shape}  ({time.time()-t0:.1f}s)")

    def ridge_sparse(Xtr, ytr, Xvl, alpha=8.0):
        return Ridge(alpha=alpha).fit(Xtr, ytr).predict(Xvl)

    oof = np.zeros(len(y))
    for tr, vl in kf.split(range(len(y))):
        oof[vl] = ridge_sparse(X_tfidf[tr], y[tr], X_tfidf[vl])
    record("B6 TF-IDF(word+char) + Ridge", oof)

    # ── Improvements: embeddings ──
    print("\n=== Embedding-based models ===")
    E_bge = encode_cached("BAAI/bge-large-en-v1.5", texts, tag="orig", bs=32)
    E_gte = encode_cached("thenlper/gte-large",      texts, tag="orig", bs=32)
    E_e5  = encode_cached("intfloat/e5-large-v2",    texts, tag="orig", bs=32,
                           prefix="query: ")
    E_cat = np.concatenate([E_bge, E_gte, E_e5], axis=1).astype(np.float32)
    print(f"  concat shape {E_cat.shape}")

    record("M1 bge-large + Ridge",
           cv_fit_predict(ridge_dense, E_bge, y, kf))
    record("M2 gte-large + Ridge",
           cv_fit_predict(ridge_dense, E_gte, y, kf))
    record("M3 e5-large-v2 + Ridge",
           cv_fit_predict(ridge_dense, E_e5, y, kf))
    record("M4 concat-3-emb + Ridge",
           cv_fit_predict(ridge_dense, E_cat, y, kf))

    # M5 XGBoost on concat
    import xgboost as xgb

    def xgb_reg(Xtr, ytr, Xvl):
        m = xgb.XGBRegressor(
            n_estimators=1200, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.4, reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0,
        )
        m.fit(Xtr, ytr, verbose=False)
        return m.predict(Xvl)

    record("M5 concat-3-emb + XGBoost(GPU)",
           cv_fit_predict(xgb_reg, E_cat, y, kf))

    # M6 Ridge on rank-transformed y
    def ridge_rank(Xtr, ytr, Xvl, alpha=1.0):
        yr = (rankdata(ytr, method="average") - 1) / (len(ytr) - 1)
        return Ridge(alpha=alpha).fit(Xtr, yr).predict(Xvl)

    record("M6 concat-3-emb + Ridge(rank(y))",
           cv_fit_predict(ridge_rank, E_cat, y, kf))

    # ── M7 stacking ──
    print("\n=== Stacking ===")
    stack_keys = [
        "B6 TF-IDF(word+char) + Ridge",
        "M1 bge-large + Ridge",
        "M2 gte-large + Ridge",
        "M3 e5-large-v2 + Ridge",
        "M5 concat-3-emb + XGBoost(GPU)",
        "M6 concat-3-emb + Ridge(rank(y))",
    ]
    X_stack = np.column_stack([oof_store[k] for k in stack_keys])

    def stack_fit(Xtr, ytr, Xvl):
        return Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xvl)

    record("M7 Ridge stack (TF-IDF + 3 emb + XGB + rankRidge)",
           cv_fit_predict(stack_fit, X_stack, y, kf))

    # ── Ranked table ──
    print("\n" + "=" * 88)
    print("RANKED (by OOF Spearman, 5-fold CV, seed=42)")
    print("=" * 88)
    tbl = pd.DataFrame(results).sort_values("spearman", ascending=False).reset_index(drop=True)
    for _, r in tbl.iterrows():
        print(f"  {r['name']:48s} | Spearman {r['spearman']:+.4f} | "
              f"Pearson {r['pearson']:+.4f} | MAE {r['mae']:.3f}")

    # Deltas vs simplest baselines
    print("\n" + "=" * 88)
    print("IMPROVEMENT OVER BASELINES (Spearman)")
    print("=" * 88)
    for base_name in ["B0 global mean", "B1 category-mean target",
                      "B3 0.5·cat + 0.5·src mean", "B4 length feats + Ridge",
                      "B6 TF-IDF(word+char) + Ridge"]:
        base = next(r for r in results if r["name"] == base_name)["spearman"]
        best = tbl.iloc[0]
        delta = best["spearman"] - base
        print(f"  {best['name']:48s}  vs  {base_name:34s}  "
              f"Δ Spearman = {delta:+.4f}")

    # dump for reuse
    np.savez(os.path.join(CACHE_DIR, "final_oof.npz"),
             y=y, **{f"oof__{k}": v for k, v in oof_store.items()})


if __name__ == "__main__":
    main()
