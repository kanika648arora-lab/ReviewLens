"""Data loading, validation, cleaning, and preprocessing for ReviewLens."""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

TEXT_COLUMN_CANDIDATES = (
    "review_text",
    "text",
    "review",
    "feedback",
    "content",
    "body",
    "comment",
    "comments",
    "review_body",
)
TITLE_COLUMN_CANDIDATES = ("title", "review_title", "headline", "summary")
LABEL_COLUMN_CANDIDATES = ("sentiment", "polarity", "label", "class", "target")

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")

POSITIVE_TOKENS = {"2", "pos", "positive", "1.0_pos", "good", "true"}
NEGATIVE_TOKENS = {"1", "neg", "negative", "0", "bad", "false"}


class DatasetValidationError(ValueError):
    """Raised when an uploaded or configured CSV dataset cannot be parsed cleanly."""


@dataclass
class CleaningReport:
    """Summary statistics produced by the dataset cleaning pipeline."""

    dataset_name: str
    dataset_path: str
    original_rows: int
    cleaned_rows: int
    positive_count: int
    negative_count: int
    removed_duplicates: int
    missing_records_handled: int
    missing_titles_filled: int
    dropped_missing_or_empty: int
    dropped_invalid_labels: int
    text_column: str
    title_column: Optional[str]
    label_column: str
    operations_applied: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def clean_review_text(value: object) -> str:
    """Normalize raw review text while preserving sentiment-bearing negations."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_sentiment_label(raw_value: object, has_polarity_1_2: bool = False) -> Optional[str]:
    """Map raw polarity/sentiment values into canonical 'Positive' / 'Negative'.

    When ``has_polarity_1_2`` is True (Amazon Polarity schema: 1=Negative, 2=Positive),
    numeric ``1`` maps to Negative and ``2`` maps to Positive.
    For general 0/1 binary schemas, ``0`` maps to Negative and ``1`` maps to Positive.
    """
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return None
    token = str(raw_value).strip().lower()
    if token.endswith(".0"):
        token = token[:-2]

    if token in {"positive", "pos", "2"}:
        return "Positive"
    if token in {"negative", "neg", "0"}:
        return "Negative"
    if token == "1":
        return "Negative" if has_polarity_1_2 else "Positive"
    return None


def read_csv_safely(csv_path: str | Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Load a CSV with encoding fallbacks and clear validation errors."""
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise DatasetValidationError(f"CSV file was not found: {path}")
    if path.stat().st_size == 0:
        raise DatasetValidationError(f"The selected CSV file '{path.name}' is empty (0 bytes).")

    # Quick binary guard (null bytes in first 2KB usually mean non-CSV binary file)
    with open(path, "rb") as probe:
        sample_bytes = probe.read(2048)
    if b"\x00" in sample_bytes:
        raise DatasetValidationError(
            f"'{path.name}' appears to be a binary file rather than a valid UTF-8/CSV file."
        )

    last_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=encoding, nrows=nrows, low_memory=False)
            if df.empty:
                raise DatasetValidationError(
                    f"The CSV file '{path.name}' contains headers or bytes but 0 data rows."
                )
            # Detect headerless Amazon Polarity CSV (3 columns where col0 is '1' or '2')
            cols_lower = [str(c).strip().lower() for c in df.columns]
            if len(df.columns) == 3 and cols_lower[0] in {"1", "2"}:
                df = pd.read_csv(
                    path,
                    encoding=encoding,
                    header=None,
                    names=["polarity", "title", "review_text"],
                    nrows=nrows,
                    low_memory=False,
                )
            return df
        except DatasetValidationError:
            raise
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DatasetValidationError(
                f"The CSV file '{path.name}' has no readable columns or data."
            ) from exc
        except pd.errors.ParserError as exc:
            raise DatasetValidationError(
                f"Malformed CSV formatting in '{path.name}': {exc}"
            ) from exc
        except Exception as exc:  # pragma: no cover - defensive fallback
            last_error = exc

    raise DatasetValidationError(
        f"Unable to read '{path.name}' as a CSV file ({last_error})."
    )


def detect_column(columns: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    """Find the first matching column name case-insensitively."""
    lookup = {str(col).strip().lower(): col for col in columns}
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    return None


def detect_batch_text_columns(df: pd.DataFrame) -> List[str]:
    """Return candidate string columns suitable for batch review prediction."""
    cols = list(df.columns)
    preferred = [c for c in cols if str(c).strip().lower() in TEXT_COLUMN_CANDIDATES]
    others = [
        c
        for c in cols
        if c not in preferred
        and (pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object)
    ]
    return preferred + others


def load_and_clean_dataset(
    csv_path: str | Path,
    text_col: Optional[str] = None,
    title_col: Optional[str] = None,
    label_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, CleaningReport]:
    """Load a labelled reviews CSV, apply cleaning, and return ``(raw_df, cleaned_df, report)``."""
    path = Path(csv_path)
    raw_df = read_csv_safely(path)
    original_rows = int(len(raw_df))

    columns = [str(c) for c in raw_df.columns]
    resolved_text = text_col or detect_column(columns, TEXT_COLUMN_CANDIDATES)
    resolved_title = title_col or detect_column(columns, TITLE_COLUMN_CANDIDATES)
    resolved_label = label_col or detect_column(columns, LABEL_COLUMN_CANDIDATES)

    if not resolved_text:
        raise DatasetValidationError(
            "Could not detect a review text column. Expected one of: "
            f"{', '.join(TEXT_COLUMN_CANDIDATES)}. Found columns: {columns}"
        )
    if not resolved_label:
        raise DatasetValidationError(
            "Could not detect a sentiment/polarity label column. Expected one of: "
            f"{', '.join(LABEL_COLUMN_CANDIDATES)}. Found columns: {columns}"
        )

    df = raw_df.copy()

    # Determine whether numeric '1' means Negative (Amazon Polarity 1/2 coding)
    sample_vals = {
        str(v).strip().lower().removesuffix(".0")
        for v in df[resolved_label].dropna().unique()[:20]
    }
    has_polarity_1_2 = "2" in sample_vals or str(resolved_label).strip().lower() == "polarity"

    # Track and handle missing values
    missing_titles_filled = 0
    if resolved_title and resolved_title in df.columns:
        missing_titles_filled = int(df[resolved_title].isna().sum())
        df[resolved_title] = df[resolved_title].fillna("")

    missing_text_or_label = int(
        (df[resolved_text].isna() | df[resolved_label].isna()).sum()
    )
    df = df.dropna(subset=[resolved_text, resolved_label]).copy()

    # Map labels explicitly
    df["sentiment"] = df[resolved_label].map(
        lambda v: normalize_sentiment_label(v, has_polarity_1_2=has_polarity_1_2)
    )
    dropped_invalid_labels = int(df["sentiment"].isna().sum())
    df = df.dropna(subset=["sentiment"]).copy()

    # Clean text fields
    df["clean_text_body"] = df[resolved_text].map(clean_review_text)
    if resolved_title and resolved_title in df.columns:
        df["clean_title"] = df[resolved_title].map(clean_review_text)
        df["combined_text"] = (df["clean_title"] + " " + df["clean_text_body"]).str.strip()
    else:
        df["clean_title"] = ""
        df["combined_text"] = df["clean_text_body"]

    empty_after_clean = int((df["combined_text"].str.len() == 0).sum())
    df = df[df["combined_text"].str.len() > 0].copy()

    # Remove duplicates (by cleaned review body to eliminate repeated reviews)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["clean_text_body"]).reset_index(drop=True)
    removed_duplicates = int(before_dedup - len(df))

    dropped_missing_or_empty = missing_text_or_label + empty_after_clean
    missing_records_handled = missing_titles_filled + dropped_missing_or_empty

    counts = df["sentiment"].value_counts().to_dict()
    positive_count = int(counts.get("Positive", 0))
    negative_count = int(counts.get("Negative", 0))

    operations = [
        {
            "step": "Missing Values Handled",
            "detail": (
                f"Filled {missing_titles_filled:,} missing title(s); dropped "
                f"{dropped_missing_or_empty:,} missing/empty review record(s)."
            ),
            "status": "Done",
        },
        {
            "step": "Duplicate Removal",
            "detail": f"Removed {removed_duplicates:,} duplicate review record(s).",
            "status": "Done",
        },
        {
            "step": "Sentiment Label Mapping",
            "detail": (
                "Mapped polarity labels to Positive / Negative "
                f"({dropped_invalid_labels:,} invalid label row(s) skipped)."
            ),
            "status": "Done",
        },
        {
            "step": "Text Normalization",
            "detail": "Decoded HTML entities, stripped tags/URLs, and normalized whitespace.",
            "status": "Done",
        },
    ]

    report = CleaningReport(
        dataset_name=path.name,
        dataset_path=str(path),
        original_rows=original_rows,
        cleaned_rows=int(len(df)),
        positive_count=positive_count,
        negative_count=negative_count,
        removed_duplicates=removed_duplicates,
        missing_records_handled=missing_records_handled,
        missing_titles_filled=missing_titles_filled,
        dropped_missing_or_empty=dropped_missing_or_empty,
        dropped_invalid_labels=dropped_invalid_labels,
        text_column=resolved_text,
        title_column=resolved_title,
        label_column=resolved_label,
        operations_applied=operations,
    )
    return raw_df, df, report
