"""Supervised ML resume category classification and evaluation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessor import clean_text

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "resume_classifier.joblib"


def build_classifier_pipeline() -> Pipeline:
    """Create a scikit-learn TF-IDF + LogisticRegression resume role classifier."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=8000,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                C=3.0,
                random_state=42,
            ),
        ),
    ])


def train_and_evaluate_classifier(
    dataset_path: str | Path,
    model_output_path: str | Path = DEFAULT_MODEL_PATH,
    test_size: float = 0.2,
) -> Dict[str, Any]:
    """Train the resume category classifier on a CSV dataset and return evaluation metrics."""
    df = pd.read_csv(dataset_path)
    if "Resume_str" in df.columns:
        text_col = "Resume_str"
    elif "Resume" in df.columns:
        text_col = "Resume"
    else:
        raise ValueError("Dataset must contain a 'Resume' or 'Resume_str' column.")

    if "Category" not in df.columns:
        raise ValueError("Dataset must contain a 'Category' column.")

    df = df.dropna(subset=[text_col, "Category"]).copy()
    df["cleaned_text"] = df[text_col].astype(str).apply(clean_text)

    X = df["cleaned_text"]
    y = df["Category"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    pipeline = build_classifier_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Cross-validation across the full dataset for stability insight.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(build_classifier_pipeline(), X, y, cv=cv, scoring="f1_macro")

    labels = sorted(y.unique())
    metrics: Dict[str, Any] = {
        "total_samples": int(len(df)),
        "num_categories": int(len(labels)),
        "categories": labels,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "cv_f1_macro_mean": round(float(cv_scores.mean()), 4),
        "cv_f1_macro_std": round(float(cv_scores.std()), 4),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
    }

    # Refit on full dataset before saving for production inference.
    full_pipeline = build_classifier_pipeline()
    full_pipeline.fit(X, y)

    out_path = Path(model_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipeline, out_path)
    metrics["model_path"] = str(out_path)
    return metrics


def load_classifier(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Load the saved resume category classifier if present, else return None."""
    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)


def predict_category(text: str, classifier=None) -> Tuple[str, float]:
    """Predict the best-matching job category and confidence probability for a resume."""
    model = classifier or load_classifier()
    if model is None:
        return "Unclassified", 0.0
    cleaned = clean_text(text)
    pred = str(model.predict([cleaned])[0])
    conf = 0.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([cleaned])[0]
        conf = round(float(probs.max()) * 100.0, 2)
    return pred, conf

