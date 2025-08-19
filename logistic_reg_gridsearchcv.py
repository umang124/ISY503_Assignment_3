"""
Train a sentiment classifier on book reviews with TF-IDF + Logistic Regression.

Artifacts saved for Flask app:
- models/logistic_regression_model.pkl  (clf)
- models/log_reg_vectorizer.pkl        (bow)
Also writes metrics to outputs/:
- metrics.json
- classification_report.txt
- confusion_matrix.png
"""

import os
import json
import re
import joblib
import nltk
import pandas as pd
from pathlib import Path
from typing import Tuple
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import numpy as np

# =========================
# Paths & I/O helpers
# =========================
DATA_POS = Path("books/positive.review")
DATA_NEG = Path("books/negative.review")
MODELS_DIR = Path("models")
OUT_DIR = Path("outputs")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

def read_lines(path: Path) -> list:
    """Read a text file into a list of lines, stripping newline characters."""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return [ln.strip() for ln in f.readlines()]

# =========================
# Load raw data
# =========================
pos_lines = read_lines(DATA_POS)
neg_lines = read_lines(DATA_NEG)

# Drop empties and dedupe to reduce noise/leakage
pos_lines = sorted(set([x for x in pos_lines if x]))
neg_lines = sorted(set([x for x in neg_lines if x]))

# Build a single frame (1=Positive, 0=Negative)
df = pd.DataFrame({
    "raw_review": pos_lines + neg_lines,
    "label": [1] * len(pos_lines) + [0] * len(neg_lines)
})

# =========================
# Stopwords (download once)
# =========================
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

STOP_WORDS = set(stopwords.words("english"))

# =========================
# Text cleanup
# =========================
def normalize_text(s: str) -> str:
    """
    Lightweight text cleaner:
    - Remove HTML tags
    - Keep alphabetic characters only
    - Lowercase + tokenize
    - Remove stopwords
    """
    s = re.sub(r"<.*?>", "", s)            # strip HTML tags
    s = re.sub(r"[^a-zA-Z]", " ", s)       # keep alphabetic chars only
    s = s.lower().split()                   # lowercase + tokenize
    s = [w for w in s if w not in STOP_WORDS]  # drop stopwords
    return " ".join(s)

df["raw_review"] = df["raw_review"].apply(normalize_text)

# (Optional) drop reviews that became empty after cleaning
df = df[df["raw_review"].str.strip().astype(bool)].reset_index(drop=True)

# =========================
# Vectorize text with TF-IDF
# =========================
# Keep your naming ('bow') for compatibility with the Flask app.
bow = TfidfVectorizer(
    max_features=10_000,
    ngram_range=(1, 2),
    min_df=2,             # ignore super-rare tokens
    sublinear_tf=True     # log-scale term frequency can help LR
)

X = bow.fit_transform(df["raw_review"])
y = df["label"].values

# =========================
# Train/valid split
# =========================
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# =========================
# Model training (Grid Search)
# =========================
# Keep class_weight='balanced' for potential class imbalance
grid_params = {
    "C": [0.1, 1, 10, 100],
    "solver": ["liblinear", "saga"],
    # A tiny L2 penalty by default; you could grid 'penalty' too if desired.
}

search = GridSearchCV(
    LogisticRegression(class_weight="balanced", max_iter=1000, n_jobs=-1),
    grid_params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=0
)
search.fit(X_tr, y_tr)

# Best estimator
clf: LogisticRegression = search.best_estimator_

# =========================
# Evaluation
# =========================
y_hat = clf.predict(X_te)
acc = accuracy_score(y_te, y_hat)
cm = confusion_matrix(y_te, y_hat, labels=[0, 1])

report_txt = classification_report(y_te, y_hat, target_names=["Negative", "Positive"])
print("Accuracy:", acc)
print("Classification Report:\n", report_txt)

# Save metrics to disk for reproducibility/reporting
with (OUT_DIR / "metrics.json").open("w", encoding="utf-8") as f:
    json.dump({
        "accuracy": acc,
        "best_params": search.best_params_,
        "n_train": int(X_tr.shape[0]),
        "n_test": int(X_te.shape[0]),
        "vocab_size": int(len(bow.vocabulary_)),
    }, f, indent=2)

with (OUT_DIR / "classification_report.txt").open("w", encoding="utf-8") as f:
    f.write(report_txt)

# =========================
# Persist artifacts for the Flask app
# =========================
joblib.dump(clf, MODELS_DIR / "logistic_regression_model.pkl")
joblib.dump(bow, MODELS_DIR / "log_reg_vectorizer.pkl")

# =========================
# Visualize confusion matrix (pure matplotlib)
# =========================
fig = plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ["Negative", "Positive"], rotation=45, ha="right")
plt.yticks(tick_marks, ["Negative", "Positive"])
thresh = cm.max() / 2.0
for i, j in np.ndindex(cm.shape):
    plt.text(j, i, format(cm[i, j], "d"),
             ha="center", va="center",
             color="white" if cm[i, j] > thresh else "black")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=160)
plt.close(fig)
