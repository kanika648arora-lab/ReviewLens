"""Model training and evaluation pipeline for ReviewLens.

Trains a Scikit-learn Pipeline combining ``TfidfVectorizer`` and
``LogisticRegression`` on an 80% / 20% stratified train/test split, evaluates
the model with accuracy, precision, recall, F1-score, and a confusion matrix,
and persists the trained pipeline to ``models/sentiment_model.pkl``.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Tuple

import joblib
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml.acquire_dataset import (
    DEFAULT_DATASET_PATH,
    LABELLING_ASSUMPTIONS_DOC,
    LABELLING_METHOD_DOC,
    ensure_dataset_available,
)
from ml.preprocessing import CleaningReport, load_and_clean_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "sentiment_model.pkl"
DEFAULT_METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"


def train_and_evaluate(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    test_size: float = 0.20,
    max_features: int = 50000,
    min_df: int = 3,
    c_value: float = 1.5,
    random_state: int = 42,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[Pipeline, dict, CleaningReport]:
    """Load, clean, split (80/20), train TF-IDF + LogReg, evaluate, and save artifacts."""
    def notify(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)

    t_start = time.perf_counter()
    resolved_dataset = Path(dataset_path)
    if not resolved_dataset.is_file() and resolved_dataset == DEFAULT_DATASET_PATH:
        notify("Acquiring ReviewLens dataset...")
        resolved_dataset, dataset_meta = ensure_dataset_available()
    else:
        dataset_meta = {}

    notify("Loading and cleaning dataset...")
    _, cleaned_df, cleaning_report = load_and_clean_dataset(resolved_dataset)

    if len(cleaned_df) < 20:
        raise ValueError(
            f"Dataset has too few cleaned records ({len(cleaned_df)}) to train and split 80/20."
        )
    if cleaned_df["sentiment"].nunique() < 2:
        raise ValueError(
            "Dataset must contain both 'Positive' and 'Negative' examples for classification."
        )

    X = cleaned_df["combined_text"]
    y = cleaned_df["sentiment"]

    notify(f"Splitting {len(cleaned_df):,} records (80% train / 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Adjust min_df safely if someone trains on a tiny custom CSV in Dataset Manager
    effective_min_df = min_df if len(X_train) >= 1000 else 1

    notify("Fitting TF-IDF vectorizer & Logistic Regression classifier...")
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    min_df=effective_min_df,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    notify("Evaluating on 20% hold-out test set...")
    y_pred = pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label="Positive", zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label="Positive", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label="Positive", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=["Negative", "Positive"]).tolist()
    cls_report = classification_report(
        y_test,
        y_pred,
        labels=["Negative", "Positive"],
        output_dict=True,
        zero_division=0,
    )

    out_model = Path(model_path)
    out_metrics = Path(metrics_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)

    notify(f"Saving trained pipeline to {out_model.name}...")
    joblib.dump(pipeline, out_model, compress=3)

    elapsed = round(time.perf_counter() - t_start, 2)
    vocab_size = int(len(pipeline.named_steps["tfidf"].vocabulary_))
    model_size_mb = round(out_model.stat().st_size / (1024 * 1024), 2)

    metrics_payload = {
        "model_name": "TF-IDF + Logistic Regression",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "training_duration_sec": elapsed,
        "model_path": (
            str(out_model.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if out_model.is_relative_to(PROJECT_ROOT)
            else str(out_model).replace("\\", "/")
        ),
        "model_size_mb": model_size_mb,
        "split": {
            "train_ratio": round(1.0 - test_size, 2),
            "test_ratio": round(test_size, 2),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "random_state": random_state,
            "stratified": True,
        },
        "hyperparameters": {
            "tfidf_max_features": max_features,
            "tfidf_min_df": effective_min_df,
            "tfidf_ngram_range": [1, 2],
            "tfidf_sublinear_tf": True,
            "vocab_size": vocab_size,
            "logreg_C": c_value,
            "logreg_max_iter": 1000,
        },
        "metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
        },
        "confusion_matrix": {
            "labels": ["Negative", "Positive"],
            "matrix": cm,
        },
        "classification_report": cls_report,
        "dataset": cleaning_report.to_dict(),
        "labelling": {
            "method": dataset_meta.get("labelling_method", LABELLING_METHOD_DOC),
            "assumptions": dataset_meta.get(
                "labelling_assumptions", LABELLING_ASSUMPTIONS_DOC
            ),
        },
    }
    out_metrics.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    notify("Training and evaluation complete.")
    return pipeline, metrics_payload, cleaning_report


def load_saved_metrics(metrics_path: str | Path = DEFAULT_METRICS_PATH) -> Optional[dict]:
    """Load saved evaluation metrics JSON if available."""
    path = Path(metrics_path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ReviewLens sentiment classifier.")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--model-out", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--metrics-out", type=str, default=str(DEFAULT_METRICS_PATH))
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--c-value", type=float, default=1.5)
    args = parser.parse_args()

    _, payload, _ = train_and_evaluate(
        dataset_path=args.dataset,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
        test_size=args.test_size,
        max_features=args.max_features,
        c_value=args.c_value,
        progress_callback=print,
    )
    m = payload["metrics"]
    cm = payload["confusion_matrix"]["matrix"]
    print("\n=== Evaluation Summary (20% Hold-out Test Set) ===")
    print(f"Train samples : {payload['split']['train_samples']:,}")
    print(f"Test samples  : {payload['split']['test_samples']:,}")
    print(f"Accuracy      : {m['accuracy']:.4f} ({m['accuracy']*100:.2f}%)")
    print(f"Precision     : {m['precision']:.4f} ({m['precision']*100:.2f}%)")
    print(f"Recall        : {m['recall']:.4f} ({m['recall']*100:.2f}%)")
    print(f"F1-Score      : {m['f1_score']:.4f} ({m['f1_score']*100:.2f}%)")
    print(f"Confusion Matrix [Neg, Pos]: {cm}")
    print(f"Saved model   : {payload['model_path']} ({payload['model_size_mb']} MB)")


if __name__ == "__main__":
    main()
