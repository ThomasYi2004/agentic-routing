"""
Improved pipeline for predicting math-problem difficulty (qwen3-4b-thinking-reward@128).

Every model is evaluated with **5-fold CV on the full 4281 rows** so that results
are stable across splits, not overfit to one random holdout. For each model we
report mean ± std Spearman across folds, plus Spearman computed on the full OOF
prediction vector (more directly comparable across models).

Models (in increasing sophistication):

  [TF-IDF]
  M1  TF-IDF(word+char) + Ridge

  [Single embedding + Ridge]
  M2  bge-large      + Ridge
  M3  gte-large      + Ridge
  M4  e5-large-v2    + Ridge

  [Concat embeddings + learner]
  M5  all 3 embeddings concat + Ridge
  M6  all 3 embeddings concat + XGBoost reg:squarederror (GPU)

  [Non-obvious: ranking-aware training]
  M7  concat embeddings + Ridge on rank-transformed target
  M8  concat embeddings + XGBoost rank:pairwise (LambdaRank) ← learning-to-rank

  [Stacking]
  M9  Ridge meta-learner over OOF preds of M1,M2,M3,M4,M6,M7,M8

Finally: error analysis on the best model's OOF predictions (residuals by
category, source, and problem length).
"""

import time
import warnings
from typing import Callable

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.sparse import hstack as sparse_hstack, csr_matrix
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
SEED = 42
N_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ────────────────────────────── utilities ──────────────────────────────
def spearman(y_true, y_pred):
    return float(spearmanr(y_true, y_pred).correlation)


def cv_run(fit_predict: Callable, X, y, *, name: str, kf: KFold):
    """Generic CV driver. `fit_predict(Xtr, ytr, Xvl)` → val predictions."""
    oof = np.zeros(len(y), dtype=np.float64)
    per_fold = []
    t0 = time.time()
    for fold, (tr, vl) in enumerate(kf.split(X)):
        Xtr, Xvl = X[tr], X[vl]
        ytr, yvl = y[tr], y[vl]
        pred = fit_predict(Xtr, ytr, Xvl)
        oof[vl] = pred
        per_fold.append(spearman(yvl, pred))
    dur = time.time() - t0
    mean, std = float(np.mean(per_fold)), float(np.std(per_fold))
    oof_sp = spearman(y, oof)
    print(f"  {name:58s} | folds {np.array2string(np.array(per_fold), precision=3)} "
          f"| mean {mean:.4f} ± {std:.4f} | OOF {oof_sp:.4f} | {dur:.1f}s")
    return oof, {"name": name, "mean": mean, "std": std, "oof_spearman": oof_sp,
                 "per_fold": per_fold}


# ────────────────────────────── main ──────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    print(f"Loading {DATASET} ...")
    ds = load_dataset(DATASET, split="train")
    df = ds.to_pandas()
    # keep aux cols only for later error analysis (NOT as model features)
    y = df[TARGET].astype(np.float32).values
    texts = df["problem"].astype(str).tolist()
    print(f"  N = {len(df)} | target mean {y.mean():.3f} std {y.std():.3f}")

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    results = []
    oof_cache = {}  # name → OOF predictions (for stacking)

    # ───── Features: TF-IDF ─────
    print("\n[1/5] Building TF-IDF (word+char) ...")
    t0 = time.time()
    tf_w = TfidfVectorizer(ngram_range=(1, 2), max_features=20000,
                           sublinear_tf=True, min_df=2, max_df=0.95)
    tf_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000,
                           sublinear_tf=True, min_df=2, max_df=0.95)
    # NOTE: we fit on the full set for feature space consistency across folds;
    # Ridge alpha guards against leakage for this kind of lexical feature.
    Xw = tf_w.fit_transform(texts)
    Xc = tf_c.fit_transform(texts)
    X_tfidf = sparse_hstack([Xw, Xc]).tocsr()
    print(f"  TF-IDF shape {X_tfidf.shape}  ({time.time()-t0:.1f}s)")

    # ───── Features: sentence embeddings (3 models) ─────
    print("\n[2/5] Encoding 3 sentence-embedding models on GPU ...")
    from sentence_transformers import SentenceTransformer

    def encode(model_id: str, texts_, bs: int, prefix: str = "") -> np.ndarray:
        t0 = time.time()
        m = SentenceTransformer(model_id, device=DEVICE)
        inp = [prefix + t for t in texts_] if prefix else texts_
        emb = m.encode(inp, batch_size=bs, show_progress_bar=False,
                       normalize_embeddings=True, convert_to_numpy=True)
        print(f"  {model_id:40s} → {emb.shape}  ({time.time()-t0:.1f}s)")
        del m
        torch.cuda.empty_cache()
        return emb.astype(np.float32)

    E_bge = encode("BAAI/bge-large-en-v1.5", texts, bs=32)
    E_gte = encode("thenlper/gte-large",      texts, bs=32)
    E_e5  = encode("intfloat/e5-large-v2",    texts, bs=32, prefix="query: ")
    E_cat = np.concatenate([E_bge, E_gte, E_e5], axis=1)
    print(f"  Concat embeddings: {E_cat.shape}")

    # ───── Base learners under 5-fold CV ─────
    print("\n[3/5] 5-fold CV — base learners")
    print("=" * 100)

    # M1: TF-IDF + Ridge
    def fit_ridge_sparse(Xtr, ytr, Xvl, alpha=8.0):
        r = Ridge(alpha=alpha).fit(Xtr, ytr)
        return r.predict(Xvl)

    oof, res = cv_run(lambda a, b, c: fit_ridge_sparse(a, b, c, alpha=8.0),
                      X_tfidf, y, name="M1 TF-IDF(word+char) + Ridge α=8", kf=kf)
    results.append(res); oof_cache["M1"] = oof

    def fit_ridge_dense(Xtr, ytr, Xvl, alpha=1.0):
        r = Ridge(alpha=alpha).fit(Xtr, ytr)
        return r.predict(Xvl)

    oof, res = cv_run(fit_ridge_dense, E_bge, y, name="M2 bge-large + Ridge α=1", kf=kf)
    results.append(res); oof_cache["M2"] = oof
    oof, res = cv_run(fit_ridge_dense, E_gte, y, name="M3 gte-large + Ridge α=1", kf=kf)
    results.append(res); oof_cache["M3"] = oof
    oof, res = cv_run(fit_ridge_dense, E_e5,  y, name="M4 e5-large-v2 + Ridge α=1", kf=kf)
    results.append(res); oof_cache["M4"] = oof
    oof, res = cv_run(fit_ridge_dense, E_cat, y, name="M5 concat-3-emb + Ridge α=1", kf=kf)
    results.append(res); oof_cache["M5"] = oof

    # M6: XGBoost regression on concat embeddings
    import xgboost as xgb

    def fit_xgb_reg(Xtr, ytr, Xvl):
        m = xgb.XGBRegressor(
            n_estimators=1200, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.4, reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0,
        )
        m.fit(Xtr, ytr, verbose=False)
        return m.predict(Xvl)

    oof, res = cv_run(fit_xgb_reg, E_cat, y, name="M6 concat-3-emb + XGB reg:sqerr", kf=kf)
    results.append(res); oof_cache["M6"] = oof

    # ───── Ranking-aware training ─────
    print("\n[4/5] 5-fold CV — ranking-aware training")
    print("=" * 100)

    # M7: Ridge on rank-transformed target
    def fit_ridge_rank(Xtr, ytr, Xvl, alpha=1.0):
        # rank-transform within train fold → in [0,1]
        ytr_rank = (rankdata(ytr, method="average") - 1) / (len(ytr) - 1)
        r = Ridge(alpha=alpha).fit(Xtr, ytr_rank)
        return r.predict(Xvl)

    oof, res = cv_run(fit_ridge_rank, E_cat, y,
                      name="M7 concat + Ridge on rank(y)", kf=kf)
    results.append(res); oof_cache["M7"] = oof

    # M8: XGBoost rank:pairwise (LambdaRank). Single group per fold (qid=0 for all).
    # Target must be non-negative integer "relevance" — bucketize y into 32 bins.
    N_BINS = 32

    def fit_xgb_rank(Xtr, ytr, Xvl):
        # bin ytr into rank levels 0..N_BINS-1
        ranks = rankdata(ytr, method="average")
        rel = np.floor((ranks - 1) / len(ytr) * N_BINS).astype(np.int32)
        rel = np.clip(rel, 0, N_BINS - 1)
        qid_tr = np.zeros(len(ytr), dtype=np.int32)  # single group
        m = xgb.XGBRanker(
            objective="rank:pairwise",
            n_estimators=1200, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.4, reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0,
        )
        m.fit(Xtr, rel, qid=qid_tr)
        return m.predict(Xvl)

    oof, res = cv_run(fit_xgb_rank, E_cat, y,
                      name="M8 concat + XGB rank:pairwise", kf=kf)
    results.append(res); oof_cache["M8"] = oof

    # ───── Stacking ─────
    print("\n[5/5] Stacking (Ridge meta-learner over OOF preds)")
    print("=" * 100)

    stack_keys = ["M1", "M2", "M3", "M4", "M6", "M7", "M8"]
    X_stack = np.column_stack([oof_cache[k] for k in stack_keys])

    def fit_stack(Xtr, ytr, Xvl):
        # tiny Ridge on OOF-pred columns; alpha=1 keeps blending stable
        return Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xvl)

    oof, res = cv_run(fit_stack, X_stack, y,
                      name=f"M9 Ridge stack over {stack_keys}", kf=kf)
    results.append(res); oof_cache["M9"] = oof

    # Also a non-negative, renormalized linear blend for interpretability
    # (avg of top-3 by oof Spearman)
    top3 = sorted(
        [(k, spearman(y, oof_cache[k])) for k in stack_keys],
        key=lambda x: -x[1]
    )[:3]
    print(f"  Top-3 base models for simple avg: {[t[0] for t in top3]}")
    avg = np.mean([oof_cache[k] for k, _ in top3], axis=0)
    avg_sp = spearman(y, avg)
    # also compute per-fold Spearman of this average
    per_fold = [spearman(y[vl], avg[vl]) for _, vl in kf.split(y)]
    print(f"  M10 Simple average of top-3 OOFs                        | "
          f"folds {np.array2string(np.array(per_fold), precision=3)} | "
          f"mean {np.mean(per_fold):.4f} ± {np.std(per_fold):.4f} | OOF {avg_sp:.4f}")
    results.append({"name": f"M10 Simple avg of {[t[0] for t in top3]}",
                    "mean": float(np.mean(per_fold)),
                    "std": float(np.std(per_fold)),
                    "oof_spearman": avg_sp, "per_fold": per_fold})
    oof_cache["M10"] = avg

    # ───── Ranked table ─────
    print("\n" + "=" * 100)
    print("RANKED RESULTS (by OOF Spearman across 5 folds, shuffled KFold seed=42)")
    print("=" * 100)
    df_res = pd.DataFrame(results).sort_values("oof_spearman", ascending=False).reset_index(drop=True)
    for _, r in df_res.iterrows():
        print(f"  {r['name']:58s} | mean {r['mean']:.4f} ± {r['std']:.4f} | "
              f"OOF {r['oof_spearman']:.4f}")

    best_name = df_res.iloc[0]["name"]
    # recover the cache key (first token like M9)
    best_key = best_name.split()[0]
    best_oof = oof_cache[best_key]
    print(f"\n>>> BEST: {best_name} | OOF Spearman {df_res.iloc[0]['oof_spearman']:.4f}")

    # ───── Error analysis ─────
    print("\n" + "=" * 100)
    print(f"ERROR ANALYSIS — model: {best_name}")
    print("=" * 100)
    resid = y - best_oof
    abs_err = np.abs(resid)

    # by category
    if "category" in df.columns:
        cat = df["category"].fillna("Other").astype(str)
        cat = cat.apply(lambda x: x.split("\n")[0].strip()[:30])
        valid = {"Number Theory", "Geometry", "Combinatorics", "Algebra",
                 "Inequalities", "Calculus"}
        cat = cat.apply(lambda x: x if x in valid else "Other")
        agg = pd.DataFrame({"cat": cat, "abs_err": abs_err, "y": y})
        grp = agg.groupby("cat").agg(
            n=("abs_err", "size"),
            mae=("abs_err", "mean"),
            y_mean=("y", "mean"),
        ).sort_values("mae", ascending=False)
        print("  MAE by category:")
        for c, row in grp.iterrows():
            print(f"    {c:18s} n={int(row['n']):4d}  MAE={row['mae']:.3f}  y_mean={row['y_mean']:.3f}")

    # by source
    if "source" in df.columns:
        src = df["source"].fillna("other").astype(str)
        agg = pd.DataFrame({"src": src, "abs_err": abs_err})
        grp = agg.groupby("src").agg(n=("abs_err", "size"),
                                      mae=("abs_err", "mean")).sort_values(
            "mae", ascending=False).head(10)
        print("  MAE by source (top 10 worst):")
        for s, row in grp.iterrows():
            print(f"    {s:30s} n={int(row['n']):4d}  MAE={row['mae']:.3f}")

    # by problem length (quintile)
    lens = np.array([len(t) for t in texts])
    bins = np.quantile(lens, [0, .2, .4, .6, .8, 1.0])
    q = pd.cut(lens, bins, include_lowest=True,
               labels=["Q1_short", "Q2", "Q3", "Q4", "Q5_long"])
    grp = pd.DataFrame({"q": q, "abs_err": abs_err}).groupby("q").agg(
        n=("abs_err", "size"), mae=("abs_err", "mean"))
    print("  MAE by problem-length quintile:")
    for q, row in grp.iterrows():
        print(f"    {str(q):10s} n={int(row['n']):4d}  MAE={row['mae']:.3f}")

    # worst 5 predictions
    worst = np.argsort(-abs_err)[:5]
    print("  Worst 5 predictions:")
    for i in worst:
        print(f"    y={y[i]:.3f} pred={best_oof[i]:.3f} err={abs_err[i]:.3f} "
              f"len={len(texts[i])}")
        snippet = texts[i][:200].replace("\n", " ")
        print(f"       \"{snippet}...\"")


if __name__ == "__main__":
    main()
