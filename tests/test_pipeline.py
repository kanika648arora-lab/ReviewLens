"""Automated verification tests for ReviewLens ML pipeline, CSV validation, and UI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.acquire_dataset import DEFAULT_BATCH_SAMPLE_PATH, DEFAULT_DATASET_PATH
from ml.predictor import SentimentPredictor
from ml.preprocessing import (
    DatasetValidationError,
    clean_review_text,
    load_and_clean_dataset,
    normalize_sentiment_label,
)
from ml.train_model import DEFAULT_MODEL_PATH, load_saved_metrics


class PreprocessingTests(unittest.TestCase):
    def test_clean_review_text_preserves_negations(self) -> None:
        raw = "<b>Not</b> great &amp; terrible battery https://example.com   overall!"
        cleaned = clean_review_text(raw)
        self.assertEqual(cleaned, "Not great & terrible battery overall!")

    def test_normalize_sentiment_label_polarity_mapping(self) -> None:
        self.assertEqual(normalize_sentiment_label(1, has_polarity_1_2=True), "Negative")
        self.assertEqual(normalize_sentiment_label("2", has_polarity_1_2=True), "Positive")
        self.assertIsNone(normalize_sentiment_label("unknown", has_polarity_1_2=True))

    def test_load_and_clean_handles_missing_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "sample.csv"
            csv_path.write_text(
                "polarity,title,review_text\n"
                '2,"Great","Loved this item very much"\n'
                '2,,"Loved this item very much"\n'
                '1,"Broken","Arrived dead on arrival"\n'
                '1,"Empty",""\n',
                encoding="utf-8",
            )
            raw_df, cleaned_df, report = load_and_clean_dataset(csv_path)
            self.assertEqual(len(raw_df), 4)
            self.assertEqual(report.original_rows, 4)
            self.assertEqual(report.removed_duplicates, 1)
            self.assertGreaterEqual(report.missing_records_handled, 2)
            self.assertEqual(report.cleaned_rows, 2)
            self.assertEqual(set(cleaned_df["sentiment"]), {"Positive", "Negative"})

    def test_invalid_csv_raises_helpful_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_csv = Path(tmp) / "empty.csv"
            empty_csv.write_bytes(b"")
            with self.assertRaises(DatasetValidationError):
                load_and_clean_dataset(empty_csv)

            binary_csv = Path(tmp) / "binary.csv"
            binary_csv.write_bytes(b"\x00\x01\x02\x03")
            with self.assertRaises(DatasetValidationError):
                load_and_clean_dataset(binary_csv)

            no_cols_csv = Path(tmp) / "bad_cols.csv"
            no_cols_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                load_and_clean_dataset(no_cols_csv)


class TrainedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.assertTrue_flag = DEFAULT_MODEL_PATH.is_file()
        cls.predictor = SentimentPredictor(DEFAULT_MODEL_PATH)

    def test_model_and_metrics_exist(self) -> None:
        self.assertTrue(DEFAULT_DATASET_PATH.is_file(), "Missing dataset/reviewlens_reviews.csv")
        self.assertTrue(DEFAULT_MODEL_PATH.is_file(), "Missing models/sentiment_model.pkl")
        metrics = load_saved_metrics()
        self.assertIsNotNone(metrics)
        self.assertGreater(metrics["metrics"]["accuracy"], 0.85)
        self.assertGreater(metrics["metrics"]["f1_score"], 0.85)
        self.assertEqual(
            metrics["split"]["train_samples"] + metrics["split"]["test_samples"],
            metrics["dataset"]["cleaned_rows"],
        )

    def test_single_predictions_are_genuine_and_accurate(self) -> None:
        pos = self.predictor.predict_single(
            "Absolutely fantastic quality! Works flawlessly and arrived quickly."
        )
        neg = self.predictor.predict_single(
            "Terrible product, broke after two days. Complete waste of money and awful support."
        )
        self.assertEqual(pos.sentiment, "Positive")
        self.assertEqual(neg.sentiment, "Negative")
        self.assertAlmostEqual(
            pos.positive_probability + pos.negative_probability, 1.0, places=5
        )
        self.assertGreater(len(pos.top_signals), 0)

    def test_batch_csv_prediction_on_unseen_test_sample(self) -> None:
        self.assertTrue(DEFAULT_BATCH_SAMPLE_PATH.is_file())
        res_df, summary = self.predictor.predict_batch_csv(DEFAULT_BATCH_SAMPLE_PATH)
        self.assertEqual(len(res_df), 100)
        self.assertEqual(summary["analyzed_count"], 100)
        self.assertIn("predicted_sentiment", res_df.columns)
        self.assertTrue(set(res_df["predicted_sentiment"]).issubset({"Positive", "Negative"}))


class UISmokeTests(unittest.TestCase):
    def test_app_instantiates_and_switches_sections(self) -> None:
        import tkinter as tk
        from app import ReviewLensApp

        try:
            app = ReviewLensApp()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
            return

        try:
            app.update()
            for key in ("overview", "analyzer", "dataset", "performance"):
                app.navigate_to(key)
                app.update()
            # Trigger a real prediction inside the UI widget
            analyzer = app.views["analyzer"]
            analyzer.review_input.insert(
                "1.0", "Amazing sound quality and comfortable fit. Highly recommended!"
            )
            analyzer._run_single_prediction()
            app.update()
            self.assertIn("POSITIVE", analyzer.sentiment_badge.cget("text"))
        finally:
            app.destroy()


if __name__ == "__main__":
    unittest.main()
