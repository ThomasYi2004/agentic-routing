"""
Stack v3 — extends stack_v2 with:

  - auxiliary features fed into the meta-learner alongside base OOFs:
      * category one-hot  (6 valid categories + Other)
      * source one-hot    (aops / olympiads / other)
      * log(1+char_len) and word_count (normalised)
      * LaTeX-density features
  - non-linear meta-learners (GradientBoosting, XGBoost) evaluated with the
    SAME 5-fold CV so numbers are directly comparable.
  - support for picking up additional FT OOFs as they land (glob on .cache).
"""

import glob
import os
import re
import warnings

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.sparse import hstack as sparse_hstack
from scipy.stats import pearsonr, rankdata, spearmanr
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

VALID_CATEGORIES = {"Number Theory", "Geometry", "Combinatorics", "Algebra",
                    "Inequalities", "Calculus"}


def sp(a, b): return float(spearmanr(a, b).correlation)
def pr(a, b): return float(pearsonr(a, b)[0])


def cv_ridge(X, y, kf, alpha=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        oof[vl] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[vl])
    return oof


def cv_ridge_rank(X, y, kf, alpha=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(range(len(y))):
        yr = (rankdata(y[tr], method="average") - 1) / (len(y[tr]) - 1)
        oof[vl] = Ridge(alpha=alpha).fit(X[tr], yr).predict(X[vl])
    return oof


def clean_category(raw: str) -> str:
    s = str(raw).split("\n")[0].strip()[:30]
    return s if s in VALID_CATEGORIES else "Other"


def aux_features(df):
    """Hand-crafted non-text features to feed the meta-learner."""
    texts = df["problem"].astype(str).tolist()
    cat = df["category"].fillna("Other").astype(str).apply(clean_category)
    src = df["source"].fillna("other").astype(str)
    cat_oh = pd.get_dummies(cat, prefix="cat").astype(np.float32)
    src_oh = pd.get_dummies(src, prefix="src").astype(np.float32)

    def extract(t):
        ws = t.split()
        n = len(t)
        return [
            np.log1p(n),                                     # log chars
            np.log1p(len(ws)),                               # log words
            (sum(len(w) for w in ws) / max(len(ws), 1)),     # avg word len
            t.count("$") / max(n, 1),                        # latex density
            t.count("\\") / max(n, 1),
            t.count("=") / max(n, 1),
            sum(c.isdigit() for c in t) / max(n, 1),
            int(bool(re.search(r"\bprove\b", t, re.I))),
            int(bool(re.search(r"\bfind\b", t, re.I))),
            int(bool(re.search(r"\bshow\b", t, re.I))),
            int(bool(re.search(r"\bhow many\b", t, re.I))),
        ]

    hf = np.asarray([extract(t) for t in texts], dtype=np.float32)
    # standardise the continuous block
    hf = (hf - hf.mean(0)) / (hf.std(0) + 1e-6)
    aux = np.column_stack([cat_oh.values, src_oh.values, hf])
    cols = list(cat_oh.columns) + list(src_oh.columns) + [
        "log_char", "log_word", "avg_word_len", "latex_dollar", "latex_bs",
        "eq_density", "digit_density",
        "has_prove", "has_find", "has_show", "has_howmany",
    ]
    return aux.astype(np.float32), cols


def main():
    print(f"Device: {DEVICE}")
    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].astype(np.float32).values
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # ── rebuild base OOFs ──
    print("\n[1] Non-FT OOFs ...")
    E_bge = np.load(f"{CACHE_DIR}/emb__BAAI_bge-large-en-v1.5__orig.npy").astype(np.float32)
    E_gte = np.load(f"{CACHE_DIR}/emb__thenlper_gte-large__orig.npy").astype(np.float32)
    E_e5  = np.load(f"{CACHE_DIR}/emb__intfloat_e5-large-v2__orig.npy").astype(np.float32)
    E_cat = np.concatenate([E_bge, E_gte, E_e5], axis=1)

    tfw = TfidfVectorizer(ngram_range=(1, 2), max_features=20000,
                          sublinear_tf=True, min_df=2, max_df=0.95)
    tfc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                          max_features=20000, sublinear_tf=True,
                          min_df=2, max_df=0.95)
    X_tfidf = sparse_hstack([tfw.fit_transform(texts),
                             tfc.fit_transform(texts)]).tocsr()

    oof = {}
    oof["B6_tfidf"] = cv_ridge(X_tfidf, y, kf, alpha=8.0)
    oof["M1_bge"]   = cv_ridge(E_bge, y, kf, alpha=1.0)
    oof["M2_gte"]   = cv_ridge(E_gte, y, kf, alpha=1.0)
    oof["M3_e5"]    = cv_ridge(E_e5,  y, kf, alpha=1.0)
    oof["M4_cat"]   = cv_ridge(E_cat, y, kf, alpha=1.0)
    oof["M6_rank"]  = cv_ridge_rank(E_cat, y, kf, alpha=1.0)

    import xgboost as xgb
    oof_xgb = np.zeros(len(y))
    for tr, vl in kf.split(range(len(y))):
        m = xgb.XGBRegressor(
            n_estimators=1200, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.4,
            reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0,
        ).fit(E_cat[tr], y[tr], verbose=False)
        oof_xgb[vl] = m.predict(E_cat[vl])
    oof["M5_xgb"] = oof_xgb

    # ── FT OOFs (auto-discover) ──
    print("\n[2] Fine-tune OOFs (auto-discovered)")
    # deberta-large runs
    for name, fn in [
        ("F1_deberta_L_s42",  "deberta_v3_large_oof.npz"),
        ("F2_deberta_L_s123", "deberta_v3_large_seed123.npz"),
        ("F5_deberta_L_s999", "deberta_v3_large_seed999.npz"),
        ("F3_deberta_B_s42",  "deberta_v3_base_seed42.npz"),
        ("F6_deberta_B_s123", "deberta_v3_base_seed123.npz"),
        ("F4_mathberta_s42",  "mathberta_seed42.npz"),
    ]:
        p = os.path.join(CACHE_DIR, fn)
        if os.path.exists(p):
            oof[name] = np.load(p)["oof"].astype(np.float64)
            print(f"  + {name:24s}  ({fn})")

    # quick print of base Spearmans
    print("\nBase model OOF scores:")
    for k, v in oof.items():
        print(f"  {k:24s}  Spearman {sp(y, v):+.4f}  MAE {mean_absolute_error(y, v):.3f}")

    # ── aux features ──
    print("\n[3] Aux features")
    aux, aux_cols = aux_features(df)
    print(f"  aux shape {aux.shape}; columns: {aux_cols}")

    # ── stacks ──
    print("\n" + "=" * 80)
    print("RIDGE STACKS")
    print("=" * 80)

    def stack_ridge(keys, tag, extras=None, alpha=1.0):
        cols = [oof[k] for k in keys]
        X = np.column_stack(cols)
        if extras is not None:
            X = np.column_stack([X, extras])
        pred = cv_ridge(X, y, kf, alpha=alpha)
        print(f"  {tag:62s}  Spearman {sp(y, pred):+.4f}  MAE {mean_absolute_error(y, pred):.3f}")
        return pred

    all_keys = list(oof.keys())
    base_stack_keys = [k for k in all_keys]

    _ = stack_ridge(base_stack_keys, "Ridge full stack")
    _ = stack_ridge(base_stack_keys, "Ridge full stack + aux features", extras=aux)

    # ── GBM stacks ──
    print("\n" + "=" * 80)
    print("GBM STACKS (GradientBoostingRegressor meta-learner)")
    print("=" * 80)

    def stack_gbm(keys, tag, extras=None, **kw):
        cols = [oof[k] for k in keys]
        X = np.column_stack(cols)
        if extras is not None:
            X = np.column_stack([X, extras])
        oof_pred = np.zeros(len(y))
        for tr, vl in kf.split(range(len(y))):
            m = GradientBoostingRegressor(
                n_estimators=kw.get("n_estimators", 500),
                max_depth=kw.get("max_depth", 3),
                learning_rate=kw.get("lr", 0.03),
                subsample=kw.get("subsample", 0.8),
                random_state=SEED,
            ).fit(X[tr], y[tr])
            oof_pred[vl] = m.predict(X[vl])
        print(f"  {tag:62s}  Spearman {sp(y, oof_pred):+.4f}  MAE {mean_absolute_error(y, oof_pred):.3f}")
        return oof_pred

    _ = stack_gbm(base_stack_keys, "GBM meta (OOFs only)")
    _ = stack_gbm(base_stack_keys, "GBM meta + aux features", extras=aux)

    # ── XGBoost stack (GPU) ──
    print("\n" + "=" * 80)
    print("XGBoost STACK (GPU meta-learner)")
    print("=" * 80)

    def stack_xgb(keys, tag, extras=None, **kw):
        cols = [oof[k] for k in keys]
        X = np.column_stack(cols)
        if extras is not None:
            X = np.column_stack([X, extras])
        X = X.astype(np.float32)
        oof_pred = np.zeros(len(y))
        for tr, vl in kf.split(range(len(y))):
            m = xgb.XGBRegressor(
                n_estimators=kw.get("n_estimators", 600),
                max_depth=kw.get("max_depth", 4),
                learning_rate=kw.get("lr", 0.03),
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=1.0, reg_lambda=5.0,
                tree_method="hist", device=DEVICE,
                random_state=SEED, verbosity=0,
            ).fit(X[tr], y[tr], verbose=False)
            oof_pred[vl] = m.predict(X[vl])
        print(f"  {tag:62s}  Spearman {sp(y, oof_pred):+.4f}  MAE {mean_absolute_error(y, oof_pred):.3f}")
        return oof_pred

    _ = stack_xgb(base_stack_keys, "XGB meta (OOFs only)")
    _ = stack_xgb(base_stack_keys, "XGB meta + aux features", extras=aux)

    # ── Feature-augmented base learner: XGB on (OOFs + aux + embeddings) ──
    print("\n" + "=" * 80)
    print("FEATURE-AUGMENTED STACK (OOFs + aux + concat-emb) — XGBoost")
    print("=" * 80)
    cols = [oof[k] for k in base_stack_keys]
    X = np.column_stack(cols + [aux, E_cat]).astype(np.float32)
    oof_pred = np.zeros(len(y))
    for tr, vl in kf.split(range(len(y))):
        m = xgb.XGBRegressor(
            n_estimators=1000, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.3,
            reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device=DEVICE,
            random_state=SEED, verbosity=0,
        ).fit(X[tr], y[tr], verbose=False)
        oof_pred[vl] = m.predict(X[vl])
    print(f"  OOFs+aux+concat-emb → XGB: Spearman {sp(y, oof_pred):+.4f}  "
          f"MAE {mean_absolute_error(y, oof_pred):.3f}")

    # save best (Ridge full stack + aux already printed above)
    print("\nDone.")


if __name__ == "__main__":
    main()
