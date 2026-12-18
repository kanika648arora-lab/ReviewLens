"""Real ML inference and batch CSV prediction service for ReviewLens."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from ml.preprocessing import (
    DatasetValidationError,
    clean_review_text,
    detect_batch_text_columns,
    detect_column,
    read_csv_safely,
    TEXT_COLUMN_CANDIDATES,
)
from ml.train_model import DEFAULT_MODEL_PATH


@dataclass
class SinglePrediction:
    """Result of predicting sentiment on a single review."""

    raw_text: str
    cleaned_text: str
    sentiment: str
    confidence: float
    positive_probability: float
    negative_probability: float
    top_signals: List[Tuple[str, float]]


class SentimentPredictor:
    """Wraps the Joblib-saved TF-IDF + Logistic Regression pipeline."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.pipeline = None
        if self.model_path.is_file():
            self.load()

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def load(self, model_path: Optional[str | Path] = None) -> None:
        target = Path(model_path) if model_path else self.model_path
        if not target.is_file():
            raise FileNotFoundError(
                f"Trained model file not found at '{target}'. Run training first."
            )
        self.pipeline = joblib.load(target)
        self.model_path = target

    def set_pipeline(self, pipeline) -> None:
        """Replace in-memory pipeline immediately after retraining."""
        self.pipeline = pipeline

    def _class_indices(self) -> Dict[str, int]:
        classes = list(self.pipeline.classes_)
        return {str(label): idx for idx, label in enumerate(classes)}

    def predict_single(self, text: str, max_signals: int = 6) -> SinglePrediction:
        if not self.is_loaded:
            raise RuntimeError("Sentiment model is not loaded. Train or load the model first.")

        cleaned = clean_review_text(text)
        if not cleaned:
            raise ValueError("Please enter a non-empty product review to analyze.")

        proba = self.pipeline.predict_proba([cleaned])[0]
        idx_map = self._class_indices()
        pos_idx = idx_map.get("Positive", 1)
        neg_idx = idx_map.get("Negative", 0)

        pos_prob = float(proba[pos_idx])
        neg_prob = float(proba[neg_idx])
        sentiment = "Positive" if pos_prob >= neg_prob else "Negative"
        confidence = max(pos_prob, neg_prob)

        top_signals = self._extract_top_signals(cleaned, pos_idx, max_signals=max_signals)
        return SinglePrediction(
            raw_text=text,
            cleaned_text=cleaned,
            sentiment=sentiment,
            confidence=confidence,
            positive_probability=pos_prob,
            negative_probability=neg_prob,
            top_signals=top_signals,
        )

    def _extract_top_signals(
        self, cleaned_text: str, pos_idx: int, max_signals: int = 6
    ) -> List[Tuple[str, float]]:
        """Identify top TF-IDF n-grams pushing the Logistic Regression log-odds."""
        try:
            tfidf = self.pipeline.named_steps["tfidf"]
            clf = self.pipeline.named_steps["clf"]
            vec = tfidf.transform([cleaned_text])
            if vec.nnz == 0:
                return []
            feature_names = tfidf.get_feature_names_out()
            # Binary LogisticRegression coef_ has shape (1, n_features) oriented toward classes_[1]
            coefs = clf.coef_[0]
            sign = 1.0 if pos_idx == 1 else -1.0
            indices = vec.indices
            values = vec.data
            contribs = [
                (str(feature_names[idx]), float(val * coefs[idx] * sign))
                for idx, val in zip(indices, values)
            ]
            contribs.sort(key=lambda item: abs(item[1]), reverse=True)
            return contribs[:max_signals]
        except Exception:
            return []

    def predict_batch_dataframe(
        self,
        df: pd.DataFrame,
        text_column: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Run genuine batch inference across a DataFrame loaded from CSV."""
        if not self.is_loaded:
            raise RuntimeError("Sentiment model is not loaded. Train or load the model first.")
        if df.empty:
            raise DatasetValidationError("The uploaded CSV contains 0 rows.")

        cols = [str(c) for c in df.columns]
        resolved_col = text_column or detect_column(cols, TEXT_COLUMN_CANDIDATES)
        if not resolved_col:
            candidates = detect_batch_text_columns(df)
            if candidates:
                resolved_col = candidates[0]
        if not resolved_col or resolved_col not in df.columns:
            raise DatasetValidationError(
                "Could not find a valid review text column in this CSV. "
                f"Available columns: {cols}. Expected a column such as "
                "'review_text', 'text', 'review', or 'feedback'."
            )

        work = df.copy()
        work["_clean_input"] = work[resolved_col].map(clean_review_text)
        total_uploaded = int(len(work))
        valid_mask = work["_clean_input"].str.len() > 0
        skipped_empty = int((~valid_mask).sum())

        valid_df = work[valid_mask].copy().reset_index(drop=True)
        if valid_df.empty:
            raise DatasetValidationError(
                f"Column '{resolved_col}' contains no non-empty text reviews to analyze."
            )

        probs = self.pipeline.predict_proba(valid_df["_clean_input"].tolist())
        idx_map = self._class_indices()
        pos_idx = idx_map.get("Positive", 1)
        neg_idx = idx_map.get("Negative", 0)

        pos_probs = probs[:, pos_idx]
        neg_probs = probs[:, neg_idx]
        sentiments = np.where(pos_probs >= neg_probs, "Positive", "Negative")
        confidences = np.maximum(pos_probs, neg_probs)

        result_df = pd.DataFrame(
            {
                "row_number": np.arange(1, len(valid_df) + 1),
                "review_text": valid_df[resolved_col].astype(str),
                "predicted_sentiment": sentiments,
                "confidence": np.round(confidences * 100.0, 2),
                "positive_probability": np.round(pos_probs * 100.0, 2),
                "negative_probability": np.round(neg_probs * 100.0, 2),
            }
        )

        pos_count = int((sentiments == "Positive").sum())
        neg_count = int((sentiments == "Negative").sum())
        summary = {
            "text_column": resolved_col,
            "total_uploaded": total_uploaded,
            "analyzed_count": int(len(result_df)),
            "skipped_empty": skipped_empty,
            "positive_count": pos_count,
            "negative_count": neg_count,
            "positive_pct": round(pos_count / len(result_df) * 100.0, 1),
            "negative_pct": round(neg_count / len(result_df) * 100.0, 1),
            "avg_confidence": round(float(confidences.mean() * 100.0), 1),
        }
        return result_df, summary

    def predict_batch_csv(
        self,
        csv_path: str | Path,
        text_column: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, dict]:
        """Validate, load, and predict sentiment for all reviews in a CSV file."""
        df = read_csv_safely(csv_path)
        return self.predict_batch_dataframe(df, text_column=text_column)
