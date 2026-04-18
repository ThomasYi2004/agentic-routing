"""
Predict math problem difficulty (qwen3-4b-thinking-reward@128) from the problem text.

Pipeline:
  1. Load FineProofs-SFT, keep only `problem` text + target.
  2. Fixed train/val split (80/20) for all comparisons.
  3. Baselines (simple):
       - Length-only decision tree (sanity floor)
       - TF-IDF + Ridge
       - TF-IDF + Decision Tree
  4. Improvements:
       - TF-IDF (word+char) + Ridge
       - Sentence-transformer embeddings + Ridge
       - Sentence-transformer embeddings + Gradient Boosting (XGBoost, GPU)
  5. Report Spearman on val for every model; print the best at the end.
"""

import argparse
import time
import warnings

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.sparse import hstack as sparse_hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def spearman(y_true, y_pred):
    return float(spearmanr(y_true, y_pred).correlation)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def report(name, y_val, pred_val, results):
    s = spearman(y_val, pred_val)
    r = rmse(y_val, pred_val)
    print(f"  {name:55s} | Spearman = {s:.4f} | RMSE = {r:.4f}")
    results.append({"name": name, "spearman": s, "rmse": r})


def length_features(texts):
    """Handcrafted length-ish features — trivial baseline signal."""
    feats = []
    for t in texts:
        words = t.split()
        feats.append([
            len(t),
            len(words),
            np.mean([len(w) for w in words]) if words else 0.0,
            t.count("$"),
            t.count("\\"),
            t.count("="),
            sum(c.isdigit() for c in t),
        ])
    return np.array(feats, dtype=np.float32)


def main(skip_embeddings: bool = False):
    print(f"Device: {DEVICE}")
    print(f"Loading {DATASET} ...")
    ds = load_dataset(DATASET, split="train")
    df = ds.to_pandas()[["problem", TARGET]].dropna().reset_index(drop=True)
    print(f"  rows = {len(df)}")
    print(f"  target: mean={df[TARGET].mean():.3f} std={df[TARGET].std():.3f} "
          f"min={df[TARGET].min():.3f} max={df[TARGET].max():.3f}")

    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].values.astype(np.float32)

    train_texts, val_texts, y_tr, y_val = train_test_split(
        texts, y, test_size=0.2, random_state=SEED
    )
    print(f"  train = {len(train_texts)}, val = {len(val_texts)}")

    results = []

    # ───────────────────────── BASELINES (simple) ─────────────────────────
    print("\n=== Baselines ===")

    # (a) Length-only decision tree — absolute sanity floor
    X_tr = length_features(train_texts)
    X_val = length_features(val_texts)
    tree = DecisionTreeRegressor(max_depth=5, random_state=SEED).fit(X_tr, y_tr)
    report("B0: length features + DecisionTree(depth=5)", y_val, tree.predict(X_val), results)

    # (b) TF-IDF (word 1-2grams) + Ridge
    t0 = time.time()
    tfidf_w = TfidfVectorizer(
        ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=2, max_df=0.95
    )
    Xtr_w = tfidf_w.fit_transform(train_texts)
    Xvl_w = tfidf_w.transform(val_texts)
    ridge = Ridge(alpha=4.0).fit(Xtr_w, y_tr)
    report(f"B1: TF-IDF(word) + Ridge  [{Xtr_w.shape[1]} feats]", y_val, ridge.predict(Xvl_w), results)
    print(f"     (fit time {time.time()-t0:.1f}s)")

    # (c) TF-IDF + Decision Tree (simple tree baseline)
    tree2 = DecisionTreeRegressor(max_depth=8, random_state=SEED).fit(Xtr_w, y_tr)
    report("B2: TF-IDF(word) + DecisionTree(depth=8)", y_val, tree2.predict(Xvl_w), results)

    # ───────────────────────── IMPROVEMENTS ─────────────────────────
    print("\n=== Improvements ===")

    # (1) Word + char TF-IDF ⇒ Ridge
    t0 = time.time()
    tfidf_c = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=20000,
        sublinear_tf=True, min_df=2, max_df=0.95,
    )
    Xtr_c = tfidf_c.fit_transform(train_texts)
    Xvl_c = tfidf_c.transform(val_texts)
    Xtr_wc = sparse_hstack([Xtr_w, Xtr_c]).tocsr()
    Xvl_wc = sparse_hstack([Xvl_w, Xvl_c]).tocsr()
    for alpha in (1.0, 2.0, 4.0, 8.0, 16.0):
        ridge = Ridge(alpha=alpha).fit(Xtr_wc, y_tr)
        report(f"I1: TF-IDF(word+char) + Ridge(alpha={alpha})", y_val, ridge.predict(Xvl_wc), results)
    print(f"     (fit time {time.time()-t0:.1f}s)")

    if skip_embeddings:
        _print_summary(results)
        return

    # (2) Sentence-transformer embeddings + Ridge
    print("\n  [encoding with BAAI/bge-small-en-v1.5 on GPU ...]")
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE)
    emb_tr = enc.encode(train_texts, batch_size=64, show_progress_bar=False,
                        normalize_embeddings=True, convert_to_numpy=True)
    emb_vl = enc.encode(val_texts, batch_size=64, show_progress_bar=False,
                        normalize_embeddings=True, convert_to_numpy=True)
    print(f"     emb shape {emb_tr.shape}, enc time {time.time()-t0:.1f}s")
    del enc
    torch.cuda.empty_cache()

    for alpha in (1.0, 4.0, 16.0, 64.0):
        ridge = Ridge(alpha=alpha).fit(emb_tr, y_tr)
        report(f"I2: bge-small + Ridge(alpha={alpha})", y_val, ridge.predict(emb_vl), results)

    # (3) Larger embedding model
    print("\n  [encoding with BAAI/bge-large-en-v1.5 on GPU ...]")
    t0 = time.time()
    enc = SentenceTransformer("BAAI/bge-large-en-v1.5", device=DEVICE)
    emb_tr_L = enc.encode(train_texts, batch_size=32, show_progress_bar=False,
                          normalize_embeddings=True, convert_to_numpy=True)
    emb_vl_L = enc.encode(val_texts, batch_size=32, show_progress_bar=False,
                          normalize_embeddings=True, convert_to_numpy=True)
    print(f"     emb shape {emb_tr_L.shape}, enc time {time.time()-t0:.1f}s")
    del enc
    torch.cuda.empty_cache()

    for alpha in (1.0, 4.0, 16.0, 64.0):
        ridge = Ridge(alpha=alpha).fit(emb_tr_L, y_tr)
        report(f"I3: bge-large + Ridge(alpha={alpha})", y_val, ridge.predict(emb_vl_L), results)

    # (4) Gradient boosting on embeddings (GPU)
    try:
        import xgboost as xgb
        t0 = time.time()
        xgbr = xgb.XGBRegressor(
            n_estimators=1000, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0,
        )
        xgbr.fit(emb_tr_L, y_tr, eval_set=[(emb_vl_L, y_val)], verbose=False)
        report("I4: bge-large + XGBoost(GPU)", y_val, xgbr.predict(emb_vl_L), results)
        print(f"     (fit time {time.time()-t0:.1f}s)")
    except Exception as e:
        print(f"  XGBoost step skipped: {e}")

    # (5) Simple blend of best two (bge-large Ridge + XGBoost, if available)
    try:
        best_ridge_alpha = max((4.0, 16.0, 64.0), key=lambda a: 0)  # placeholder
        # pick best ridge alpha for bge-large from results
        rows = [r for r in results if r["name"].startswith("I3:")]
        best_row = max(rows, key=lambda r: r["spearman"])
        best_alpha = float(best_row["name"].split("alpha=")[1].rstrip(")"))
        r_best = Ridge(alpha=best_alpha).fit(emb_tr_L, y_tr)
        blend = 0.5 * r_best.predict(emb_vl_L) + 0.5 * xgbr.predict(emb_vl_L)
        report(f"I5: 0.5·(bge-large+Ridge α={best_alpha}) + 0.5·XGB", y_val, blend, results)
    except Exception as e:
        print(f"  Blend step skipped: {e}")

    _print_summary(results)


def _print_summary(results):
    print("\n" + "=" * 80)
    print("RESULTS (sorted by Spearman, held-out val)")
    print("=" * 80)
    df = pd.DataFrame(results).sort_values("spearman", ascending=False).reset_index(drop=True)
    for _, r in df.iterrows():
        print(f"  {r['name']:55s} | Spearman = {r['spearman']:.4f} | RMSE = {r['rmse']:.4f}")
    best = df.iloc[0]
    print("\n>>> BEST MODEL <<<")
    print(f"    {best['name']}")
    print(f"    Spearman = {best['spearman']:.4f}")
    print(f"    RMSE     = {best['rmse']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-embeddings", action="store_true",
                    help="Run only TF-IDF/tree baselines (no GPU embeddings).")
    args = ap.parse_args()
    main(skip_embeddings=args.skip_embeddings)
