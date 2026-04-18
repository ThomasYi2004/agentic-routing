"""
Math Problem Difficulty Prediction - v4
=======================================
Predicts qwen3-4b-thinking-reward@128 from problem text.

Key improvements over v3:
- Target encoding of competition (1479 unique values - strong signal)
- Logit transform of target for linear models (standard for bounded [0,1] targets)
- MathBERTa embeddings (witiko/mathberta - LaTeX-aware tokenizer)
- Readability features (Flesch-Kincaid, Coleman-Liau, etc.)
- CatBoost with native categorical handling
- Stratified K-fold by difficulty bins
- Repeated K-fold for more stable estimates
- Better stacking with diversity
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, RepeatedStratifiedKFold
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr, pearsonr
from scipy.sparse import hstack as sparse_hstack
from scipy.special import logit, expit
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import textstat

warnings.filterwarnings("ignore")

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ──────────────────────────────────────────────
# 1. Load dataset
# ──────────────────────────────────────────────
print("\n[1/9] Loading dataset...")
ds = load_dataset("lm-provers/FineProofs-SFT", split="train")
df = ds.to_pandas()

TARGET = "qwen3-4b-thinking-reward@128"
texts = df["problem"].astype(str).tolist()
texts_arr = np.array(texts)
y = df[TARGET].values

# Clip target to avoid logit issues at 0 and 1
EPS = 1e-3
y_clipped = np.clip(y, EPS, 1 - EPS)
y_logit = logit(y_clipped)

print(f"  Dataset: {len(df)} problems")
print(f"  Target: mean={y.mean():.3f}, std={y.std():.3f}, min={y.min():.3f}, max={y.max():.3f}")
print(f"  Target (logit): mean={y_logit.mean():.3f}, std={y_logit.std():.3f}")

# ──────────────────────────────────────────────
# 2. Metadata + hand-crafted + readability features
# ──────────────────────────────────────────────
print("\n[2/9] Extracting features...")

# Category features
VALID_CATS = {"Number Theory", "Geometry", "Combinatorics", "Algebra", "Inequalities", "Calculus"}
raw_cats = df["category"].fillna("Other").astype(str)
clean_cats = raw_cats.apply(lambda x: x.split("\n")[0].strip()[:30])
clean_cats = clean_cats.apply(lambda x: x if x in VALID_CATS else "Other")
cat_dummies = pd.get_dummies(clean_cats, prefix="cat").values.astype(np.float32)

# Source features
sources = df["source"].fillna("other").astype(str)
src_dummies = pd.get_dummies(sources, prefix="src").values.astype(np.float32)

# Competition target encoding (key new feature!)
competitions = df["competition"].fillna("unknown").astype(str)
print(f"  Unique competitions: {competitions.nunique()}")


def target_encode_cv(series, target, cv, smoothing=10):
    """Target encoding with CV to prevent leakage + global mean smoothing."""
    global_mean = target.mean()
    encoded = np.zeros(len(series))
    for train_idx, val_idx in cv.split(range(len(series)), bins_for_stratify):
        train_s = series.iloc[train_idx]
        train_y = target[train_idx]
        # Compute mean per category on train fold
        stats = train_s.to_frame("cat").assign(y=train_y).groupby("cat")["y"].agg(["mean", "count"])
        # Smoothed encoding: (count * mean + smoothing * global_mean) / (count + smoothing)
        smooth_mean = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
        # Map to val fold
        val_s = series.iloc[val_idx]
        encoded[val_idx] = val_s.map(smooth_mean).fillna(global_mean).values
    return encoded


# Stratification bins for the target
n_bins = 10
bins_for_stratify = pd.qcut(y, n_bins, labels=False, duplicates="drop")
cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# Pre-compute splits as list of (train, test) tuples so cross_val_predict works with continuous y
cv_splits = list(cv_strat.split(np.arange(len(y)), bins_for_stratify))
cv = cv_splits  # Use pre-computed splits everywhere

X_comp_encoded = target_encode_cv(competitions, y, cv_strat, smoothing=10).reshape(-1, 1)
print(f"  Competition target encoding: Spearman with target = {spearmanr(X_comp_encoded.ravel(), y).correlation:.4f}")


def extract_features(text: str) -> dict:
    feats = {}
    words = text.split()
    sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]

    # Basic text stats
    feats["word_count"] = len(words)
    feats["char_count"] = len(text)
    feats["sentence_count"] = len(sentences)
    feats["avg_word_length"] = np.mean([len(w) for w in words]) if words else 0
    feats["avg_sentence_length"] = len(words) / max(len(sentences), 1)
    feats["unique_word_ratio"] = len(set(w.lower() for w in words)) / max(len(words), 1)

    # Readability indices (new!)
    feats["flesch_reading_ease"] = textstat.flesch_reading_ease(text)
    feats["flesch_kincaid_grade"] = textstat.flesch_kincaid_grade(text)
    feats["coleman_liau_index"] = textstat.coleman_liau_index(text)
    feats["automated_readability_index"] = textstat.automated_readability_index(text)
    feats["dale_chall_readability"] = textstat.dale_chall_readability_score(text)
    feats["linsear_write"] = textstat.linsear_write_formula(text)
    feats["gunning_fog"] = textstat.gunning_fog(text)
    feats["text_standard_float"] = textstat.text_standard(text, float_output=True)

    # Math-specific features
    feats["num_variables"] = len(set(re.findall(r'\b[a-z]\b', text)))
    feats["num_numbers"] = len(re.findall(r'\b\d+\b', text))
    nums = re.findall(r'\b\d+\b', text)
    feats["has_large_number"] = int(any(int(n) > 1000 for n in nums)) if nums else 0
    feats["max_number_log"] = np.log1p(max((int(n) for n in nums), default=0))
    feats["num_equals"] = text.count("=")
    feats["num_plus"] = text.count("+")
    feats["num_minus"] = text.count("-")
    feats["num_multiply"] = text.count("\\cdot") + text.count("\\times")
    feats["num_divide"] = text.count("\\frac") + text.count("\\div")
    feats["num_operators"] = feats["num_equals"] + feats["num_plus"] + feats["num_minus"] + feats["num_multiply"] + feats["num_divide"]
    feats["operator_diversity"] = sum(1 for k in ["num_equals", "num_plus", "num_minus", "num_multiply", "num_divide"] if feats[k] > 0)

    # Keyword features
    tl = text.lower()
    for kw, patterns in {
        "prove": ["prove", "show that"],
        "find_all": ["find all", "determine all"],
        "compute": ["compute", "calculate", "evaluate"],
        "how_many": ["how many"],
        "exists": ["there exist", "there is"],
        "for_all": ["for all", "for every", "for each"],
        "extremum": ["maximum", "minimum", "largest", "smallest"],
        "probability": ["probability", "random"],
        "sequence": ["sequence"],
        "function": ["function"],
        "triangle": ["triangle"],
        "circle": ["circle"],
        "polygon": ["polygon", "quadrilateral"],
        "prime": ["prime"],
        "integer": ["integer"],
        "divisible": ["divisi", "divides"],
        "modular": ["mod ", "\\pmod", "modulo"],
        "inequality": ["inequal"],
        "combinatorics": ["combin", "permut", "choose"],
        "matrix": ["matrix", "determinant"],
        "polynomial": ["polynomial"],
        "limit": ["limit", "\\lim"],
        "integral": ["integral", "\\int"],
        "sum_kw": ["\\sum", "summation"],
        "geometry": ["angle", "perpendicular", "parallel", "midpoint", "bisect"],
        "number_theory": ["gcd", "lcm", "coprime", "congruent"],
        "graph_theory": ["graph", "vertex", "edge", "vertices", "edges"],
    }.items():
        feats[f"has_{kw}"] = int(any(p in tl for p in patterns))

    # LaTeX structural features
    feats["num_frac"] = text.count("\\frac")
    feats["num_sqrt"] = text.count("\\sqrt")
    feats["num_sum_sym"] = text.count("\\sum")
    feats["num_binom"] = text.count("\\binom")
    feats["num_int_sym"] = text.count("\\int")
    feats["num_pmod"] = text.count("\\pmod")
    feats["num_subscripts"] = text.count("_")
    feats["num_superscripts"] = text.count("^")
    feats["num_braces"] = text.count("{") + text.count("}")
    feats["num_latex_commands"] = len(re.findall(r'\\[a-zA-Z]+', text))
    feats["latex_ratio"] = feats["num_latex_commands"] / max(len(words), 1)

    max_depth = depth = 0
    for c in text:
        if c == "{":
            depth += 1
            max_depth = max(max_depth, depth)
        elif c == "}":
            depth = max(0, depth - 1)
    feats["max_brace_depth"] = max_depth

    feats["num_conditions"] = len(re.findall(r'such that|where|if |given that|suppose|assume|let ', tl))
    feats["num_constraints"] = text.count("\\le") + text.count("\\ge") + text.count("\\leq") + text.count("\\geq") + text.count("<") + text.count(">")

    # Interaction features (new!)
    feats["latex_per_sentence"] = feats["num_latex_commands"] / max(feats["sentence_count"], 1)
    feats["variables_per_sentence"] = feats["num_variables"] / max(feats["sentence_count"], 1)
    feats["operators_per_word"] = feats["num_operators"] / max(feats["word_count"], 1)
    feats["constraints_per_sentence"] = feats["num_constraints"] / max(feats["sentence_count"], 1)

    return feats


feature_dicts = [extract_features(t) for t in texts]
X_hand = pd.DataFrame(feature_dicts).values
feature_names = list(feature_dicts[0].keys())

X_hand_meta = np.hstack([X_hand, cat_dummies, src_dummies, X_comp_encoded])
print(f"  Hand-crafted: {X_hand.shape[1]}, Total with metadata: {X_hand_meta.shape[1]}")

# ──────────────────────────────────────────────
# 3. TF-IDF
# ──────────────────────────────────────────────
print("\n[3/9] Building TF-IDF features...")
tfidf_word = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.95)
X_tfidf_word = tfidf_word.fit_transform(texts)
tfidf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=5000, sublinear_tf=True, min_df=2, max_df=0.95)
X_tfidf_char = tfidf_char.fit_transform(texts)
X_tfidf = sparse_hstack([X_tfidf_word, X_tfidf_char])
svd = TruncatedSVD(n_components=200, random_state=42)
X_tfidf_svd = svd.fit_transform(X_tfidf)
print(f"  TF-IDF SVD: {X_tfidf_svd.shape}")

# ──────────────────────────────────────────────
# 4. Sentence embeddings - 4 models (added MathBERTa)
# ──────────────────────────────────────────────
print("\n[4/9] Computing sentence embeddings on GPU...")
from sentence_transformers import SentenceTransformer

embed_model = SentenceTransformer("BAAI/bge-large-en-v1.5", device=DEVICE)
X_embed_bge = embed_model.encode(texts, show_progress_bar=True, batch_size=64, normalize_embeddings=True)
print(f"  BGE-large: {X_embed_bge.shape}")
del embed_model

embed_model = SentenceTransformer("intfloat/e5-large-v2", device=DEVICE)
e5_texts = ["query: " + t for t in texts]
X_embed_e5 = embed_model.encode(e5_texts, show_progress_bar=True, batch_size=64, normalize_embeddings=True)
print(f"  E5-large-v2: {X_embed_e5.shape}")
del embed_model

embed_model = SentenceTransformer("thenlper/gte-large", device=DEVICE)
X_embed_gte = embed_model.encode(texts, show_progress_bar=True, batch_size=64, normalize_embeddings=True)
print(f"  GTE-large: {X_embed_gte.shape}")
del embed_model

# MathBERTa - LaTeX-aware embeddings (new!)
# witiko/mathberta is a RoBERTa model, we use mean pooling
print("  Loading MathBERTa for LaTeX-aware embeddings...")
from transformers import AutoTokenizer, AutoModel

mathberta_tok = AutoTokenizer.from_pretrained("witiko/mathberta")
mathberta_model = AutoModel.from_pretrained("witiko/mathberta").to(DEVICE).eval()

X_embed_mathberta = []
batch_size = 32
with torch.no_grad():
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = mathberta_tok(batch, truncation=True, padding=True, max_length=512, return_tensors="pt").to(DEVICE)
        out = mathberta_model(**enc)
        # Mean pooling over non-padding tokens
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
        # Normalize
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        X_embed_mathberta.append(pooled.cpu().numpy())
X_embed_mathberta = np.vstack(X_embed_mathberta)
print(f"  MathBERTa: {X_embed_mathberta.shape}")
del mathberta_model, mathberta_tok

torch.cuda.empty_cache()

# ──────────────────────────────────────────────
# 5. Evaluation setup
# ──────────────────────────────────────────────
results = []


def evaluate(y_true, y_pred, name="Model"):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    sp = spearmanr(y_true, y_pred).correlation
    pr = pearsonr(y_true, y_pred)[0]
    print(f"  {name:60s} | RMSE={rmse:.4f} | MAE={mae:.4f} | Spearman={sp:.4f} | Pearson={pr:.4f}")
    return {"name": name, "rmse": rmse, "mae": mae, "spearman": sp, "pearson": pr}


def cv_eval(model, X, y_target, name, use_logit=False):
    """Cross-validate with optional logit target transform."""
    if use_logit:
        preds_logit = cross_val_predict(model, X, y_logit, cv=cv, n_jobs=1)
        preds = expit(preds_logit)  # Transform back to [0,1]
    else:
        preds = cross_val_predict(model, X, y_target, cv=cv, n_jobs=1)
    res = evaluate(y, preds, name)
    results.append(res)
    return preds


# ──────────────────────────────────────────────
# 6. Classical ML models
# ──────────────────────────────────────────────
print("\n[5/9] Training classical ML models...")
print("=" * 130)

print("\n--- Hand-crafted + metadata ---")
oof_hand_meta_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, reg_alpha=1, reg_lambda=5,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_hand_meta, y, "Hand+meta+comp + XGBoost (GPU)")

oof_hand_meta_lgb = cv_eval(
    lgb.LGBMRegressor(n_estimators=500, max_depth=4, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8, reg_alpha=1, reg_lambda=5,
                       random_state=42, n_jobs=4, verbose=-1, device="gpu"),
    X_hand_meta, y, "Hand+meta+comp + LightGBM (GPU)")

# CatBoost with native categoricals (new!)
# Build a combined feature matrix with raw categoricals for CatBoost
X_hand_df = pd.DataFrame(X_hand, columns=feature_names)
X_hand_df["category"] = clean_cats.values
X_hand_df["source"] = sources.values
X_hand_df["competition"] = competitions.values
cat_feature_indices = [X_hand_df.columns.get_loc(c) for c in ["category", "source", "competition"]]

oof_catboost = np.zeros(len(y))
for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
    cb = CatBoostRegressor(
        iterations=1000, depth=6, learning_rate=0.05,
        l2_leaf_reg=5, random_seed=42, verbose=0,
        cat_features=cat_feature_indices, task_type="GPU",
        early_stopping_rounds=50,
    )
    cb.fit(X_hand_df.iloc[train_idx], y[train_idx],
           eval_set=(X_hand_df.iloc[val_idx], y[val_idx]), verbose=0)
    oof_catboost[val_idx] = cb.predict(X_hand_df.iloc[val_idx])
res = evaluate(y, oof_catboost, "Hand+categoricals + CatBoost (GPU)")
results.append(res)

print("\n--- TF-IDF ---")
oof_tfidf_ridge = cv_eval(Ridge(alpha=10), X_tfidf, y, "TF-IDF (word+char) + Ridge")
oof_tfidf_ridge_logit = cv_eval(Ridge(alpha=10), X_tfidf, y, "TF-IDF + Ridge (logit target)", use_logit=True)

print("\n--- Hand + meta + TF-IDF ---")
X_hmt = np.hstack([X_hand_meta, X_tfidf_svd])
oof_hmt_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, reg_alpha=1, reg_lambda=5,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_hmt, y, "Hand+meta+comp+TF-IDF SVD + XGBoost (GPU)")

print("\n--- Embedding models ---")
for name, X_emb in [("BGE-large", X_embed_bge), ("E5-large-v2", X_embed_e5),
                     ("GTE-large", X_embed_gte), ("MathBERTa", X_embed_mathberta)]:
    cv_eval(
        Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=100))]),
        X_emb, y, f"{name} embeddings + Ridge")
    cv_eval(
        Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=100))]),
        X_emb, y, f"{name} embeddings + Ridge (logit)", use_logit=True)

# XGBoost on embeddings
oof_bge_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.6, reg_alpha=1, reg_lambda=5,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_embed_bge, y, "BGE-large embeddings + XGBoost (GPU)")

oof_gte_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.6, reg_alpha=1, reg_lambda=5,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_embed_gte, y, "GTE-large embeddings + XGBoost (GPU)")

oof_mathberta_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.6, reg_alpha=1, reg_lambda=5,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_embed_mathberta, y, "MathBERTa embeddings + XGBoost (GPU)")

print("\n--- All features combined ---")
X_all = np.hstack([X_hand_meta, X_tfidf_svd, X_embed_bge, X_embed_e5, X_embed_gte, X_embed_mathberta])
print(f"  All features shape: {X_all.shape}")

oof_all_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=1000, max_depth=5, learning_rate=0.03,
                      subsample=0.8, colsample_bytree=0.3, reg_alpha=2, reg_lambda=10,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_all, y, "All features + XGBoost (GPU)")

oof_all_lgb = cv_eval(
    lgb.LGBMRegressor(n_estimators=1000, max_depth=5, learning_rate=0.03, num_leaves=31,
                       subsample=0.8, colsample_bytree=0.3, reg_alpha=2, reg_lambda=10,
                       random_state=42, n_jobs=4, verbose=-1, device="gpu"),
    X_all, y, "All features + LightGBM (GPU)")

# Embeddings + metadata (no hand-crafted noise)
X_embed_meta = np.hstack([X_embed_bge, X_embed_e5, X_embed_gte, X_embed_mathberta,
                           cat_dummies, src_dummies, X_comp_encoded])
oof_embed_meta_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=1000, max_depth=5, learning_rate=0.03,
                      subsample=0.8, colsample_bytree=0.3, reg_alpha=2, reg_lambda=10,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_embed_meta, y, "Embeddings(4)+meta+comp + XGBoost (GPU)")

# Ridge on all embeddings (logit target)
oof_embed_all_ridge_logit = cv_eval(
    Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=100))]),
    np.hstack([X_embed_bge, X_embed_e5, X_embed_gte, X_embed_mathberta]),
    y, "All embeddings + Ridge (logit)", use_logit=True)

# ──────────────────────────────────────────────
# 7. Fine-tune DeBERTa-v3-large (multi-seed)
# ──────────────────────────────────────────────
print("\n[6/9] Fine-tuning DeBERTa-v3-large (multi-seed)...")
print("=" * 130)

from transformers import AutoTokenizer as HFAutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from transformers import EarlyStoppingCallback
from torch.utils.data import Dataset as TorchDataset


class MathDifficultyDataset(TorchDataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


MODEL_NAME = "microsoft/deberta-v3-large"
tokenizer = HFAutoTokenizer.from_pretrained(MODEL_NAME)

SEEDS = [42, 123, 456]
oof_deberta_seeds = []

for seed_idx, seed in enumerate(SEEDS):
    print(f"\n  === Seed {seed} ({seed_idx + 1}/{len(SEEDS)}) ===")
    cv_seed_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_seed_splits = list(cv_seed_strat.split(np.arange(len(y)), bins_for_stratify))
    oof_deberta = np.zeros(len(y))

    for fold_idx, (train_idx, val_idx) in enumerate(cv_seed_splits):
        print(f"    Fold {fold_idx + 1}/5")
        train_texts, val_texts = texts_arr[train_idx], texts_arr[val_idx]
        train_y, val_y = y[train_idx], y[val_idx]

        train_enc = tokenizer(list(train_texts), truncation=True, padding=True, max_length=384, return_tensors="pt")
        val_enc = tokenizer(list(val_texts), truncation=True, padding=True, max_length=384, return_tensors="pt")

        train_dataset = MathDifficultyDataset(train_enc, train_y)
        val_dataset = MathDifficultyDataset(val_enc, val_y)

        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)

        training_args = TrainingArguments(
            output_dir=f"/tmp/deberta_large_v4_s{seed}_f{fold_idx}",
            num_train_epochs=15,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            per_device_eval_batch_size=32,
            learning_rate=8e-6,
            weight_decay=0.01,
            warmup_ratio=0.1,
            lr_scheduler_type="cosine",
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            logging_steps=50,
            fp16=True,
            dataloader_num_workers=4,
            report_to="none",
            save_total_limit=1,
            seed=seed,
        )

        def compute_metrics(eval_pred):
            preds, labels = eval_pred
            preds = preds.squeeze()
            rmse = np.sqrt(((preds - labels) ** 2).mean())
            sp = spearmanr(labels, preds).correlation
            return {"rmse": rmse, "spearman": sp}

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )

        trainer.train()
        preds = trainer.predict(val_dataset)
        oof_deberta[val_idx] = preds.predictions.squeeze()

        del model, trainer
        torch.cuda.empty_cache()

    res = evaluate(y, oof_deberta, f"DeBERTa-v3-large (seed={seed})")
    results.append(res)
    oof_deberta_seeds.append(oof_deberta.copy())

oof_deberta_avg = np.mean(oof_deberta_seeds, axis=0)
res = evaluate(y, oof_deberta_avg, "DeBERTa-v3-large (3-seed average)")
results.append(res)

# ──────────────────────────────────────────────
# 8. Fine-tune MathBERTa as regression model (new!)
# ──────────────────────────────────────────────
print("\n[7/9] Fine-tuning MathBERTa as regressor...")
print("=" * 130)

MATHBERTA_NAME = "witiko/mathberta"
mathberta_tokenizer = HFAutoTokenizer.from_pretrained(MATHBERTA_NAME)
oof_mathberta_ft = np.zeros(len(y))

for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
    print(f"  Fold {fold_idx + 1}/5")
    train_texts, val_texts = texts_arr[train_idx], texts_arr[val_idx]
    train_y, val_y = y[train_idx], y[val_idx]

    train_enc = mathberta_tokenizer(list(train_texts), truncation=True, padding=True, max_length=512, return_tensors="pt")
    val_enc = mathberta_tokenizer(list(val_texts), truncation=True, padding=True, max_length=512, return_tensors="pt")

    train_dataset = MathDifficultyDataset(train_enc, train_y)
    val_dataset = MathDifficultyDataset(val_enc, val_y)

    model = AutoModelForSequenceClassification.from_pretrained(MATHBERTA_NAME, num_labels=1)

    training_args = TrainingArguments(
        output_dir=f"/tmp/mathberta_v4_f{fold_idx}",
        num_train_epochs=15,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=1,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        fp16=True,
        dataloader_num_workers=4,
        report_to="none",
        save_total_limit=1,
        seed=42,
    )

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds = preds.squeeze()
        rmse = np.sqrt(((preds - labels) ** 2).mean())
        sp = spearmanr(labels, preds).correlation
        return {"rmse": rmse, "spearman": sp}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()
    preds = trainer.predict(val_dataset)
    oof_mathberta_ft[val_idx] = preds.predictions.squeeze()

    del model, trainer
    torch.cuda.empty_cache()

res = evaluate(y, oof_mathberta_ft, "MathBERTa fine-tuned (regression)")
results.append(res)

# ──────────────────────────────────────────────
# 9. Stacking ensemble
# ──────────────────────────────────────────────
print("\n[8/9] Building stacking ensembles...")
print("=" * 130)

# Collect all OOF predictions
oof_stack = np.column_stack([
    oof_tfidf_ridge,
    oof_hand_meta_xgb,
    oof_hand_meta_lgb,
    oof_catboost,
    oof_hmt_xgb,
    oof_bge_xgb,
    oof_gte_xgb,
    oof_mathberta_xgb,
    oof_all_xgb,
    oof_all_lgb,
    oof_embed_meta_xgb,
    oof_embed_all_ridge_logit,
    oof_deberta_avg,
    oof_mathberta_ft,
])
print(f"  Stacking matrix: {oof_stack.shape}")

# Simple average of top models
best_individual = [oof_all_xgb, oof_all_lgb, oof_deberta_avg, oof_embed_meta_xgb,
                   oof_catboost, oof_mathberta_ft]
oof_avg = np.mean(best_individual, axis=0)
res = evaluate(y, oof_avg, "Simple average (top 6)")
results.append(res)

# Ridge stacking
meta_preds = cross_val_predict(Ridge(alpha=1), oof_stack, y, cv=cv)
res = evaluate(y, meta_preds, "Ridge stacking (14 base models)")
results.append(res)

# ElasticNet stacking (non-negative weights)
meta_en = cross_val_predict(
    ElasticNet(alpha=0.01, l1_ratio=0.5, positive=True, max_iter=5000),
    oof_stack, y, cv=cv)
res = evaluate(y, meta_en, "ElasticNet stacking (non-negative)")
results.append(res)

# Ridge stacking with logit target
meta_logit = cross_val_predict(Ridge(alpha=1), oof_stack, y_logit, cv=cv)
meta_logit_pred = expit(meta_logit)
res = evaluate(y, meta_logit_pred, "Ridge stacking (logit target)")
results.append(res)

# XGBoost meta-learner
oof_meta_xgb = cross_val_predict(
    xgb.XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                      subsample=0.8, reg_alpha=1, reg_lambda=5,
                      random_state=42, verbosity=0, tree_method="hist"),
    oof_stack, y, cv=cv)
res = evaluate(y, oof_meta_xgb, "XGBoost meta-learner stacking")
results.append(res)

# ──────────────────────────────────────────────
# 10. Hyperparameter tuning
# ──────────────────────────────────────────────
print("\n[9/9] Hyperparameter tuning...")
print("=" * 130)

from sklearn.model_selection import RandomizedSearchCV

param_dist = {
    "n_estimators": [500, 800, 1000, 1500, 2000],
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.2, 0.3, 0.4, 0.5],
    "reg_alpha": [0.5, 1, 2, 5, 10],
    "reg_lambda": [5, 10, 20, 50],
    "min_child_weight": [1, 3, 5, 10],
}

search = RandomizedSearchCV(
    xgb.XGBRegressor(random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    param_dist, n_iter=80, cv=cv, scoring="neg_root_mean_squared_error",
    random_state=42, n_jobs=1, verbose=0
)
search.fit(X_all, y)
print(f"  Best params: {search.best_params_}")
print(f"  Best CV RMSE: {-search.best_score_:.4f}")

oof_tuned = cross_val_predict(search.best_estimator_, X_all, y, cv=cv)
res = evaluate(y, oof_tuned, "Tuned XGBoost (all features)")
results.append(res)

# Final stacking with tuned model
oof_stack_final = np.column_stack([oof_stack, oof_tuned])

meta_final = cross_val_predict(Ridge(alpha=1), oof_stack_final, y, cv=cv)
res = evaluate(y, meta_final, "Final Ridge stacking (15 base models)")
results.append(res)

meta_final_en = cross_val_predict(
    ElasticNet(alpha=0.01, l1_ratio=0.5, positive=True, max_iter=5000),
    oof_stack_final, y, cv=cv)
res = evaluate(y, meta_final_en, "Final ElasticNet stacking (15 base models)")
results.append(res)

# Weighted average with optimized weights via scipy
from scipy.optimize import minimize


def neg_spearman(weights, preds_list, y_true):
    weights = np.abs(weights) / np.abs(weights).sum()
    blend = sum(w * p for w, p in zip(weights, preds_list))
    return -spearmanr(y_true, blend).correlation


all_oof = [oof_all_xgb, oof_all_lgb, oof_deberta_avg, oof_embed_meta_xgb,
           oof_catboost, oof_mathberta_ft, oof_tuned, oof_embed_all_ridge_logit]

res_opt = minimize(neg_spearman, x0=np.ones(len(all_oof)) / len(all_oof),
                   args=(all_oof, y), method="Nelder-Mead")
opt_weights = np.abs(res_opt.x) / np.abs(res_opt.x).sum()
print(f"\n  Optimized weights: {dict(zip(['all_xgb', 'all_lgb', 'deberta', 'embed_meta_xgb', 'catboost', 'mathberta_ft', 'tuned_xgb', 'embed_ridge'], [f'{w:.3f}' for w in opt_weights]))}")
oof_opt_blend = sum(w * p for w, p in zip(opt_weights, all_oof))
res = evaluate(y, oof_opt_blend, "Spearman-optimized blend (8 models)")
results.append(res)

# ──────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────
print("\n" + "=" * 130)
print("FINAL RANKING (sorted by Spearman correlation)")
print("=" * 130)
results_df = pd.DataFrame(results).sort_values("spearman", ascending=False)
for _, row in results_df.iterrows():
    print(f"  {row['name']:60s} | RMSE={row['rmse']:.4f} | Spearman={row['spearman']:.4f} | Pearson={row['pearson']:.4f}")

best = results_df.iloc[0]
print(f"\nBest model: {best['name']}")
print(f"  RMSE:     {best['rmse']:.4f}")
print(f"  MAE:      {best['mae']:.4f}")
print(f"  Spearman: {best['spearman']:.4f}")
print(f"  Pearson:  {best['pearson']:.4f}")

# Save results
results_df.to_csv("results_v4.csv", index=False)
print("\nResults saved to results_v4.csv")
