"""Phase 1 — classical ML baseline: TF-IDF + Logistic Regression.

Concepts in play here:
  - TF-IDF (Term Frequency-Inverse Document Frequency): turns each review
    into a sparse vector of word weights. A word's weight is high if it
    appears often in THIS review but rarely across all reviews — i.e. it's
    distinctive. "the" gets low weight; "outstanding" gets high weight.
  - Logistic Regression: a linear classifier. It learns a weight per word;
    the sum of (word_present * weight) becomes the score for "positive".
    The sign of the score is the prediction; the magnitude → confidence.
  - We chain them into a sklearn `Pipeline` so vectorization + classification
    travel together. One object, one .fit(), one .predict().
"""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

from .data import load_imdb

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "classical.joblib"


def build_pipeline() -> Pipeline:
    """Build (but don't train) the TF-IDF → LogReg pipeline.

    Hyperparameters worth knowing:
      - ngram_range=(1, 2): use single words AND adjacent word pairs.
        Pairs catch phrases like "not good" that single words miss.
      - min_df=5: ignore words appearing in fewer than 5 reviews (noise).
      - max_df=0.9: ignore words appearing in >90% of reviews (uninformative).
      - max_features=50000: cap vocabulary size to keep training fast.
      - sublinear_tf=True: dampens repeated-word frequency with log(1+tf).
        A word appearing 10 times isn't 10x more meaningful than once.
      - C=1.0: LogReg regularization strength. Lower C = more regularization.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=5,
                    max_df=0.9,
                    max_features=50_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    solver="liblinear",  # fast for sparse, high-dim input
                ),
            ),
        ]
    )


def train_and_save() -> dict:
    """Train on IMDB train split, evaluate on test split, save to disk."""
    print("Loading IMDB dataset...")
    train_x, train_y, test_x, test_y = load_imdb()
    print(f"  train: {len(train_x)} reviews, test: {len(test_x)} reviews")

    print("Training TF-IDF + LogisticRegression...")
    pipe = build_pipeline()
    pipe.fit(train_x, train_y)

    print("Evaluating on test set...")
    preds = pipe.predict(test_x)
    acc = accuracy_score(test_y, preds)
    report = classification_report(test_y, preds, target_names=["negative", "positive"])
    print(f"  accuracy: {acc:.4f}")
    print(report)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved model → {MODEL_PATH}")

    return {"accuracy": acc, "model_path": str(MODEL_PATH)}


def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run: python train.py classical"
        )
    return joblib.load(MODEL_PATH)


def predict(text: str) -> tuple[int, float]:
    """Return (label, confidence). label: 0=neg, 1=pos. confidence in [0.5, 1.0]."""
    pipe = load_model()
    proba = pipe.predict_proba([text])[0]
    label = int(proba.argmax())
    return label, float(proba[label])
