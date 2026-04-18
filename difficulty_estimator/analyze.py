"""
Diagnostic analysis of the best stacked model (M9) from improve.py.

Goal: understand what the model has learned — NOT to improve it further.

Sections
========
 1. Rebuild M1..M9 5-fold OOF predictions (embeddings cached to disk).
 2. Controlled experiments:
      A. Leave-one-out feature ablation on the stack (drop each base learner).
      B. Input-perturbation experiments on bge-large + Ridge (cheapest pipeline
         that still hits ≈0.52 Spearman; delta vs baseline is what matters):
           - shuffle word order
           - strip all LaTeX (\commands and $...$)
           - strip all digits
           - keep first 60 chars only
           - keep ONLY a handful of category keywords (triangle, prime, ...)
           - keep length only (replace text with " ".join(["x"] * word_count))
 3. Robustness slices for the best stack:
      - length quintile
      - category
      - proof-style ("prove"/"show") vs compute-style ("find"/"compute"/"how many")
 4. Worst-10 % residuals: KMeans cluster on bge-large embeddings; report the
    dominant category / length / y-distribution per cluster + 2 samples each.
"""

import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.sparse import hstack as sparse_hstack
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
np.set_printoptions(precision=3, suppress=True)

DATASET = "lm-provers/FineProofs-SFT"
TARGET = "qwen3-4b-thinking-reward@128"
SEED = 42
N_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def sp(a, b):
    return float(spearmanr(a, b).correlation)


def cv_ridge(X, y, kf, alpha=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(X):
        oof[vl] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[vl])
    return oof


def cv_ridge_rank(X, y, kf, alpha=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(X):
        yr = (rankdata(y[tr], method="average") - 1) / (len(y[tr]) - 1)
        oof[vl] = Ridge(alpha=alpha).fit(X[tr], yr).predict(X[vl])
    return oof


def cv_xgb_reg(X, y, kf):
    import xgboost as xgb
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(X):
        m = xgb.XGBRegressor(
            n_estimators=1200, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.4, reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0,
        ).fit(X[tr], y[tr], verbose=False)
        oof[vl] = m.predict(X[vl])
    return oof


def cv_xgb_rank(X, y, kf, n_bins=32):
    import xgboost as xgb
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, vl in kf.split(X):
        ytr = y[tr]
        rel = np.floor((rankdata(ytr, method="average") - 1) / len(ytr) * n_bins
                       ).astype(np.int32).clip(0, n_bins - 1)
        qid = np.zeros(len(ytr), dtype=np.int32)
        m = xgb.XGBRanker(
            objective="rank:pairwise",
            n_estimators=1200, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.4, reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0,
        ).fit(X[tr], rel, qid=qid)
        oof[vl] = m.predict(X[vl])
    return oof


def encode_cached(model_id: str, texts: list, prefix: str = "", bs: int = 32,
                  tag: str = "") -> np.ndarray:
    safe = model_id.replace("/", "_")
    path = os.path.join(CACHE_DIR, f"emb__{safe}__{tag}.npy")
    if os.path.exists(path):
        arr = np.load(path)
        if len(arr) == len(texts):
            print(f"  cached {model_id} [{tag}] → {arr.shape}")
            return arr.astype(np.float32)
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    m = SentenceTransformer(model_id, device=DEVICE)
    inp = [prefix + t for t in texts] if prefix else texts
    emb = m.encode(inp, batch_size=bs, show_progress_bar=False,
                   normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    np.save(path, emb)
    print(f"  encoded {model_id} [{tag}] → {emb.shape}  ({time.time()-t0:.1f}s)")
    del m
    torch.cuda.empty_cache()
    return emb


def stack_ridge_oof(oof_cols: dict, y, kf, alpha=1.0):
    X = np.column_stack(list(oof_cols.values()))
    return cv_ridge(X, y, kf, alpha=alpha)


# ────────────────────────────── main ──────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    print("Loading dataset ...")
    df = load_dataset(DATASET, split="train").to_pandas()
    texts = df["problem"].astype(str).tolist()
    y = df[TARGET].astype(np.float32).values
    print(f"  N = {len(df)}")

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # ── 1. Rebuild OOF preds (reuse improve.py base set) ──
    print("\n[1] Rebuilding base-learner OOF predictions ...")
    E_bge = encode_cached("BAAI/bge-large-en-v1.5", texts, tag="orig", bs=32)
    E_gte = encode_cached("thenlper/gte-large",     texts, tag="orig", bs=32)
    E_e5  = encode_cached("intfloat/e5-large-v2",   texts, tag="orig", bs=32, prefix="query: ")
    E_cat = np.concatenate([E_bge, E_gte, E_e5], axis=1)

    tf_w = TfidfVectorizer(ngram_range=(1, 2), max_features=20000,
                           sublinear_tf=True, min_df=2, max_df=0.95).fit_transform(texts)
    tf_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000,
                           sublinear_tf=True, min_df=2, max_df=0.95).fit_transform(texts)
    X_tfidf = sparse_hstack([tf_w, tf_c]).tocsr()

    oof = {}
    oof["M1_tfidf"]     = cv_ridge(X_tfidf, y, kf, alpha=8.0)
    oof["M2_bge"]       = cv_ridge(E_bge,   y, kf, alpha=1.0)
    oof["M3_gte"]       = cv_ridge(E_gte,   y, kf, alpha=1.0)
    oof["M4_e5"]        = cv_ridge(E_e5,    y, kf, alpha=1.0)
    oof["M6_xgb"]       = cv_xgb_reg(E_cat, y, kf)
    oof["M7_rank_r"]    = cv_ridge_rank(E_cat, y, kf, alpha=1.0)
    oof["M8_xgb_rank"]  = cv_xgb_rank(E_cat, y, kf)
    for k, v in oof.items():
        print(f"  {k:14s}  Spearman = {sp(y, v):.4f}")

    oof_stack_full = stack_ridge_oof(oof, y, kf, alpha=1.0)
    sp_full = sp(y, oof_stack_full)
    print(f"  M9 full stack       Spearman = {sp_full:.4f}")

    # ══════════════════════════════════════════════════════════════
    # 2A.  Leave-one-out ablation of stack components
    # ══════════════════════════════════════════════════════════════
    print("\n[2A] Stack leave-one-out ablation")
    rows = []
    for drop in oof.keys():
        sub = {k: v for k, v in oof.items() if k != drop}
        o = stack_ridge_oof(sub, y, kf, alpha=1.0)
        rows.append({"drop": drop, "spearman": sp(y, o),
                     "delta_vs_full": sp(y, o) - sp_full})
    ab = pd.DataFrame(rows).sort_values("delta_vs_full").reset_index(drop=True)
    print(ab.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    # ══════════════════════════════════════════════════════════════
    # 2B.  Input-perturbation experiments (bge-large + Ridge)
    # ══════════════════════════════════════════════════════════════
    print("\n[2B] Input-perturbation experiments (bge-large + Ridge, 5-fold CV)")

    rng = np.random.default_rng(SEED)
    CATEGORY_KW = [
        "triangle", "circle", "polygon", "quadrilateral", "angle",
        "prime", "integer", "divisor", "polynomial", "sequence",
        "probability", "function", "graph", "matrix", "inequality",
    ]

    def perturb_shuffle(t: str) -> str:
        ws = t.split()
        rng.shuffle(ws)
        return " ".join(ws)

    def perturb_no_latex(t: str) -> str:
        t = re.sub(r"\$[^$]*\$", " ", t)
        t = re.sub(r"\\[a-zA-Z]+", " ", t)
        return re.sub(r"\s+", " ", t).strip()

    def perturb_no_digits(t: str) -> str:
        return re.sub(r"\d", "", t)

    def perturb_first60(t: str) -> str:
        return t[:60]

    def perturb_keywords_only(t: str) -> str:
        tl = t.lower()
        return " ".join([kw for kw in CATEGORY_KW if kw in tl]) or "x"

    def perturb_length_only(t: str) -> str:
        # text carrying ONLY length information
        n = len(t.split())
        return " ".join(["x"] * max(n, 1))

    perturbations = {
        "baseline (orig)":        (lambda t: t,               "orig"),
        "shuffle words":          (perturb_shuffle,           "shuffle"),
        "strip LaTeX":            (perturb_no_latex,          "nolatex"),
        "strip digits":           (perturb_no_digits,         "nodigits"),
        "first 60 chars":         (perturb_first60,           "first60"),
        "keywords only":          (perturb_keywords_only,     "kwonly"),
        "length only (x x x...)": (perturb_length_only,       "lenonly"),
    }

    pert_rows = []
    for label, (fn, tag) in perturbations.items():
        mod_texts = [fn(t) for t in texts]
        E = encode_cached("BAAI/bge-large-en-v1.5", mod_texts, tag=tag, bs=32)
        oof_p = cv_ridge(E, y, kf, alpha=1.0)
        pert_rows.append({"perturbation": label, "spearman": sp(y, oof_p)})
    pdf = pd.DataFrame(pert_rows)
    base = pdf.loc[pdf["perturbation"] == "baseline (orig)", "spearman"].values[0]
    pdf["delta_vs_base"] = pdf["spearman"] - base
    print(pdf.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    # ══════════════════════════════════════════════════════════════
    # 3.  Robustness slicing of the best stack (M9)
    # ══════════════════════════════════════════════════════════════
    print("\n[3] Robustness slices (Spearman within each subgroup, M9 stack)")

    # length quintile
    lens = np.array([len(t) for t in texts])
    q_edges = np.quantile(lens, [0, .2, .4, .6, .8, 1.0])
    q_lbl = np.array(pd.cut(lens, q_edges, include_lowest=True,
                            labels=["Q1_short", "Q2", "Q3", "Q4", "Q5_long"]))
    print("  By length quintile:")
    for q in ["Q1_short", "Q2", "Q3", "Q4", "Q5_long"]:
        m = (q_lbl == q)
        print(f"    {q:10s}  n={m.sum():4d}  Spearman={sp(y[m], oof_stack_full[m]):.4f}"
              f"  len∈[{lens[m].min()},{lens[m].max()}]")

    # category
    if "category" in df.columns:
        raw = df["category"].fillna("Other").astype(str)
        clean = raw.apply(lambda x: x.split("\n")[0].strip()[:30])
        valid = {"Number Theory", "Geometry", "Combinatorics", "Algebra",
                 "Inequalities", "Calculus"}
        cat = clean.apply(lambda x: x if x in valid else "Other").values
        print("  By category:")
        for c in sorted(set(cat)):
            m = (cat == c)
            if m.sum() < 30:
                continue
            print(f"    {c:15s}  n={m.sum():4d}  Spearman={sp(y[m], oof_stack_full[m]):.4f}")

    # proof vs computation style
    proof_pat = re.compile(r"\b(prove|show\s+that|demonstrate)\b", re.I)
    comp_pat = re.compile(r"\b(find|compute|evaluate|how\s+many|determine)\b", re.I)
    is_proof = np.array([bool(proof_pat.search(t)) for t in texts])
    is_comp = np.array([bool(comp_pat.search(t)) for t in texts])
    # bucket: proof-only, compute-only, both, neither
    print("  By problem style (regex on prompt):")
    for label, mask in [
        ("proof-only",    is_proof & ~is_comp),
        ("compute-only", ~is_proof &  is_comp),
        ("both",          is_proof &  is_comp),
        ("neither",      ~is_proof & ~is_comp),
    ]:
        print(f"    {label:13s}  n={mask.sum():4d}  "
              f"Spearman={sp(y[mask], oof_stack_full[mask]):.4f}  "
              f"y_mean={y[mask].mean():.3f}")

    # ══════════════════════════════════════════════════════════════
    # 4.  Worst-10 % residuals: cluster + summarise
    # ══════════════════════════════════════════════════════════════
    print("\n[4] Worst-10 % residuals: KMeans(k=4) on bge-large embeddings")
    resid = y - oof_stack_full
    abs_err = np.abs(resid)
    k = int(0.10 * len(y))
    worst_idx = np.argsort(-abs_err)[:k]

    km = KMeans(n_clusters=4, random_state=SEED, n_init=10).fit(E_bge[worst_idx])
    labels = km.labels_

    if "category" in df.columns:
        raw = df["category"].fillna("Other").astype(str)
        clean = raw.apply(lambda x: x.split("\n")[0].strip()[:30])
        valid = {"Number Theory", "Geometry", "Combinatorics", "Algebra",
                 "Inequalities", "Calculus"}
        cat = clean.apply(lambda x: x if x in valid else "Other").values
    else:
        cat = np.array(["NA"] * len(y))

    print(f"  total worst = {k}  (|err| ≥ {abs_err[worst_idx].min():.3f})")
    for c in range(4):
        mem = worst_idx[labels == c]
        cats = pd.Series(cat[mem]).value_counts().head(3).to_dict()
        y_mean = y[mem].mean()
        pred_mean = oof_stack_full[mem].mean()
        resid_sign = "model UNDER-predicts" if resid[mem].mean() > 0 else "model OVER-predicts"
        print(f"\n  Cluster {c}  (n={len(mem)})  y̅={y_mean:.3f}  pred̅={pred_mean:.3f}"
              f"  → {resid_sign} (mean resid {resid[mem].mean():+.3f})")
        print(f"    categories: {cats}")
        print(f"    avg len = {np.mean([len(texts[i]) for i in mem]):.0f} chars")
        # 2 examples nearest centroid
        d = np.linalg.norm(E_bge[mem] - km.cluster_centers_[c], axis=1)
        for i in mem[np.argsort(d)[:2]]:
            snippet = texts[i][:180].replace("\n", " ")
            print(f"    y={y[i]:.2f} pred={oof_stack_full[i]:.2f} | \"{snippet}...\"")

    # dump residuals for optional downstream use
    np.savez(os.path.join(CACHE_DIR, "m9_oof.npz"),
             y=y, oof=oof_stack_full, resid=resid)


if __name__ == "__main__":
    main()
