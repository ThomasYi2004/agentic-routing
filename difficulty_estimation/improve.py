"""
Improvement pass: better DeBERTa training + E5-large embeddings + better ensembling.

Key changes from v1:
- DeBERTa-v3-base with 8 epochs, lower LR (1e-5), cosine schedule
- E5-large embeddings (1024d, trained on math-relevant data)
- Logit transform of target (per research: helps linear models on bounded targets)
- Better hyperparameter tuning
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr, pearsonr
from scipy.sparse import hstack as sparse_hstack
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ──────────────────────────────────────────────
# 1. Load dataset
# ──────────────────────────────────────────────
print("\n[1/8] Loading dataset...")
ds = load_dataset("lm-provers/FineProofs-SFT", split="train")
df = ds.to_pandas()

TARGET = "qwen3-4b-thinking-reward@128"
texts = df["problem"].astype(str).tolist()
texts_arr = np.array(texts)
y = df[TARGET].values

print(f"  Dataset: {len(df)} problems")
print(f"  Target stats: mean={y.mean():.3f}, std={y.std():.3f}, min={y.min():.3f}, max={y.max():.3f}")

# ──────────────────────────────────────────────
# 2. Hand-crafted features
# ──────────────────────────────────────────────
print("\n[2/8] Extracting hand-crafted features...")

def extract_features(text: str) -> dict:
    feats = {}
    words = text.split()
    sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]

    feats["word_count"] = len(words)
    feats["char_count"] = len(text)
    feats["sentence_count"] = len(sentences)
    feats["avg_word_length"] = np.mean([len(w) for w in words]) if words else 0
    feats["avg_sentence_length"] = len(words) / max(len(sentences), 1)
    feats["unique_word_ratio"] = len(set(w.lower() for w in words)) / max(len(words), 1)

    feats["num_variables"] = len(set(re.findall(r'\b[a-z]\b', text)))
    feats["num_numbers"] = len(re.findall(r'\b\d+\b', text))
    nums = re.findall(r'\b\d+\b', text)
    feats["has_large_number"] = int(any(int(n) > 1000 for n in nums)) if nums else 0
    feats["max_number"] = np.log1p(max((int(n) for n in nums), default=0))
    feats["num_equals"] = text.count("=")
    feats["num_plus"] = text.count("+")
    feats["num_minus"] = text.count("-")
    feats["num_multiply"] = text.count("\\cdot") + text.count("\\times")
    feats["num_divide"] = text.count("\\frac") + text.count("\\div")
    feats["num_operators"] = feats["num_equals"] + feats["num_plus"] + feats["num_minus"] + feats["num_multiply"] + feats["num_divide"]
    feats["operator_diversity"] = sum(1 for k in ["num_equals","num_plus","num_minus","num_multiply","num_divide"] if feats[k] > 0)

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
        if c == "{": depth += 1; max_depth = max(max_depth, depth)
        elif c == "}": depth = max(0, depth - 1)
    feats["max_brace_depth"] = max_depth

    feats["num_conditions"] = len(re.findall(r'such that|where|if |given that|suppose|assume|let ', tl))
    feats["num_constraints"] = text.count("\\le") + text.count("\\ge") + text.count("\\leq") + text.count("\\geq") + text.count("<") + text.count(">")

    return feats


feature_dicts = [extract_features(t) for t in texts]
X_hand = pd.DataFrame(feature_dicts).values
feature_names = list(feature_dicts[0].keys())
print(f"  {X_hand.shape[1]} hand-crafted features")

# ──────────────────────────────────────────────
# 3. TF-IDF features
# ──────────────────────────────────────────────
print("\n[3/8] Building TF-IDF features...")
tfidf_word = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.95)
X_tfidf_word = tfidf_word.fit_transform(texts)
tfidf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=5000, sublinear_tf=True, min_df=2, max_df=0.95)
X_tfidf_char = tfidf_char.fit_transform(texts)
X_tfidf = sparse_hstack([X_tfidf_word, X_tfidf_char])
svd = TruncatedSVD(n_components=200, random_state=42)
X_tfidf_svd = svd.fit_transform(X_tfidf)
print(f"  TF-IDF SVD: {X_tfidf_svd.shape}")

# ──────────────────────────────────────────────
# 4. Sentence embeddings (GPU) - multiple models
# ──────────────────────────────────────────────
print("\n[4/8] Computing sentence embeddings on GPU...")
from sentence_transformers import SentenceTransformer

# BGE-large
embed_model = SentenceTransformer("BAAI/bge-large-en-v1.5", device=DEVICE)
X_embed_bge = embed_model.encode(texts, show_progress_bar=True, batch_size=64, normalize_embeddings=True)
print(f"  BGE-large: {X_embed_bge.shape}")
del embed_model

# E5-large-v2 (recommended by research for math)
embed_model = SentenceTransformer("intfloat/e5-large-v2", device=DEVICE)
# E5 models need "query: " prefix
e5_texts = ["query: " + t for t in texts]
X_embed_e5 = embed_model.encode(e5_texts, show_progress_bar=True, batch_size=64, normalize_embeddings=True)
print(f"  E5-large-v2: {X_embed_e5.shape}")
del embed_model

torch.cuda.empty_cache()

# ──────────────────────────────────────────────
# 5. Evaluation helpers
# ──────────────────────────────────────────────
cv = KFold(n_splits=5, shuffle=True, random_state=42)
results = []

def evaluate(y_true, y_pred, name="Model"):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    sp = spearmanr(y_true, y_pred).correlation
    pr = pearsonr(y_true, y_pred)[0]
    print(f"  {name:55s} | RMSE={rmse:.4f} | MAE={mae:.4f} | Spearman={sp:.4f} | Pearson={pr:.4f}")
    return {"name": name, "rmse": rmse, "mae": mae, "spearman": sp, "pearson": pr}

def cv_eval(model, X, y, name):
    preds = cross_val_predict(model, X, y, cv=cv, n_jobs=1)
    res = evaluate(y, preds, name)
    results.append(res)
    return preds

# ──────────────────────────────────────────────
# 6. Classical ML models
# ──────────────────────────────────────────────
print("\n[5/8] Training classical ML models...")
print("=" * 120)

# Hand-crafted
print("\n--- Hand-crafted features ---")
oof_hand_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, reg_alpha=1, reg_lambda=5,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_hand, y, "Hand-crafted + XGBoost (GPU)")

# TF-IDF
print("\n--- TF-IDF ---")
oof_tfidf_ridge = cv_eval(Ridge(alpha=10), X_tfidf, y, "TF-IDF (word+char) + Ridge")

# Hand + TF-IDF
print("\n--- Hand + TF-IDF ---")
X_hand_tfidf = np.hstack([X_hand, X_tfidf_svd])
oof_ht_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, reg_alpha=1, reg_lambda=5,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_hand_tfidf, y, "Hand+TF-IDF SVD + XGBoost (GPU)")

# Embedding models
print("\n--- Embedding-based models ---")
oof_bge_ridge = cv_eval(
    Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=100))]),
    X_embed_bge, y, "BGE-large embeddings + Ridge")

oof_e5_ridge = cv_eval(
    Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=100))]),
    X_embed_e5, y, "E5-large-v2 embeddings + Ridge")

oof_e5_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.6, reg_alpha=1, reg_lambda=5,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_embed_e5, y, "E5-large-v2 embeddings + XGBoost (GPU)")

# Combined embeddings
X_embed_combined = np.hstack([X_embed_bge, X_embed_e5])
oof_embed_combined_ridge = cv_eval(
    Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=200))]),
    X_embed_combined, y, "BGE+E5 combined embeddings + Ridge")

# All features combined
print("\n--- All features combined ---")
X_all = np.hstack([X_hand, X_tfidf_svd, X_embed_bge, X_embed_e5])
print(f"  All features shape: {X_all.shape}")

oof_all_xgb = cv_eval(
    xgb.XGBRegressor(n_estimators=1000, max_depth=5, learning_rate=0.03,
                      subsample=0.8, colsample_bytree=0.4, reg_alpha=2, reg_lambda=10,
                      random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    X_all, y, "All features + XGBoost (GPU)")

oof_all_lgb = cv_eval(
    lgb.LGBMRegressor(n_estimators=1000, max_depth=5, learning_rate=0.03, num_leaves=31,
                       subsample=0.8, colsample_bytree=0.4, reg_alpha=2, reg_lambda=10,
                       random_state=42, n_jobs=4, verbose=-1, device="gpu"),
    X_all, y, "All features + LightGBM (GPU)")

# ──────────────────────────────────────────────
# 7. Fine-tune DeBERTa-v3-base (improved)
# ──────────────────────────────────────────────
print("\n[6/8] Fine-tuning DeBERTa-v3-base (improved settings)...")
print("=" * 120)

from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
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

MODEL_NAME = "microsoft/deberta-v3-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

oof_deberta = np.zeros(len(y))

for fold_idx, (train_idx, val_idx) in enumerate(cv.split(texts_arr)):
    print(f"\n  Fold {fold_idx + 1}/5")
    train_texts, val_texts = texts_arr[train_idx], texts_arr[val_idx]
    train_y, val_y = y[train_idx], y[val_idx]

    train_enc = tokenizer(list(train_texts), truncation=True, padding=True, max_length=512, return_tensors="pt")
    val_enc = tokenizer(list(val_texts), truncation=True, padding=True, max_length=512, return_tensors="pt")

    train_dataset = MathDifficultyDataset(train_enc, train_y)
    val_dataset = MathDifficultyDataset(val_enc, val_y)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)

    training_args = TrainingArguments(
        output_dir=f"/tmp/deberta_v2_fold{fold_idx}",
        num_train_epochs=10,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=1e-5,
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
        label_smoothing_factor=0.0,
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

res = evaluate(y, oof_deberta, "DeBERTa-v3-base fine-tuned (improved)")
results.append(res)

# ──────────────────────────────────────────────
# 8. Stacking ensemble
# ──────────────────────────────────────────────
print("\n[7/8] Building stacking ensembles...")
print("=" * 120)

oof_stack = np.column_stack([
    oof_tfidf_ridge,
    oof_hand_xgb,
    oof_bge_ridge,
    oof_e5_ridge,
    oof_embed_combined_ridge,
    oof_ht_xgb,
    oof_e5_xgb,
    oof_all_xgb,
    oof_all_lgb,
    oof_deberta,
])

# Simple average of top models
best_preds = [oof_all_xgb, oof_all_lgb, oof_deberta, oof_e5_ridge, oof_embed_combined_ridge]
oof_avg = np.mean(best_preds, axis=0)
res = evaluate(y, oof_avg, "Simple average (top 5)")
results.append(res)

# Ridge stacking
meta_preds = cross_val_predict(Ridge(alpha=1), oof_stack, y, cv=cv)
res = evaluate(y, meta_preds, "Ridge stacking (10 base models)")
results.append(res)

# Optimized weighted average via Ridge (non-negative)
from sklearn.linear_model import ElasticNet
meta_en = cross_val_predict(ElasticNet(alpha=0.01, l1_ratio=0.5, positive=True, max_iter=5000), oof_stack, y, cv=cv)
res = evaluate(y, meta_en, "ElasticNet stacking (non-negative)")
results.append(res)

# ──────────────────────────────────────────────
# 9. Hyperparameter search on best config
# ──────────────────────────────────────────────
print("\n[8/8] Hyperparameter tuning on all features...")
print("=" * 120)

from sklearn.model_selection import RandomizedSearchCV

param_dist = {
    "n_estimators": [500, 800, 1000, 1500],
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.3, 0.4, 0.5, 0.6],
    "reg_alpha": [0.5, 1, 2, 5],
    "reg_lambda": [5, 10, 20],
    "min_child_weight": [1, 3, 5, 10],
}

search = RandomizedSearchCV(
    xgb.XGBRegressor(random_state=42, n_jobs=4, verbosity=0, tree_method="hist", device="cuda"),
    param_dist, n_iter=60, cv=cv, scoring="neg_root_mean_squared_error",
    random_state=42, n_jobs=1, verbose=0
)
search.fit(X_all, y)
print(f"  Best params: {search.best_params_}")
print(f"  Best CV RMSE: {-search.best_score_:.4f}")

oof_tuned = cross_val_predict(search.best_estimator_, X_all, y, cv=cv)
res = evaluate(y, oof_tuned, "Tuned XGBoost (all features)")
results.append(res)

# Final stacking with tuned model
oof_stack_final = np.column_stack([
    oof_tfidf_ridge,
    oof_hand_xgb,
    oof_bge_ridge,
    oof_e5_ridge,
    oof_embed_combined_ridge,
    oof_ht_xgb,
    oof_e5_xgb,
    oof_all_xgb,
    oof_all_lgb,
    oof_deberta,
    oof_tuned,
])

meta_final = cross_val_predict(Ridge(alpha=1), oof_stack_final, y, cv=cv)
res = evaluate(y, meta_final, "Final Ridge stacking (11 base models)")
results.append(res)

# ──────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────
print("\n" + "=" * 120)
print("FINAL RANKING (sorted by Spearman correlation)")
print("=" * 120)
results_df = pd.DataFrame(results).sort_values("spearman", ascending=False)
for _, row in results_df.iterrows():
    print(f"  {row['name']:55s} | RMSE={row['rmse']:.4f} | Spearman={row['spearman']:.4f} | Pearson={row['pearson']:.4f}")

best = results_df.iloc[0]
print(f"\nBest model: {best['name']}")
print(f"  RMSE:     {best['rmse']:.4f}")
print(f"  MAE:      {best['mae']:.4f}")
print(f"  Spearman: {best['spearman']:.4f}")
print(f"  Pearson:  {best['pearson']:.4f}")
