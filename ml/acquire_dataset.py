"""Dataset acquisition utilities for ReviewLens.

Handles extracting the genuine Amazon Review Polarity dataset from a local
archive (such as ``archive-amazon reviews.zip``) or downloading it from public
repositories when running in a fresh environment without the local zip.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_DATASET_PATH = DATASET_DIR / "reviewlens_reviews.csv"
DEFAULT_BATCH_SAMPLE_PATH = DATASET_DIR / "sample_batch_reviews.csv"
DATASET_META_PATH = DATASET_DIR / "dataset_metadata.json"

DEFAULT_ARCHIVE_CANDIDATES = [
    Path(r"c:\Users\kanik\OneDrive\Desktop\DEC INTERNSHIPS\archive-amazon reviews.zip"),
    PROJECT_ROOT / "archive-amazon reviews.zip",
    Path.home() / "Downloads" / "archive-amazon reviews.zip",
]

# Public Hugging Face dataset server parquet mirror for fancyzhx/amazon_polarity
HF_PARQUET_URLS = [
    "https://huggingface.co/datasets/fancyzhx/amazon_polarity/resolve/main/amazon_polarity/train-00000-of-00004.parquet",
]

LABELLING_METHOD_DOC = (
    "The Amazon Review Polarity benchmark (Zhang, Zhao & LeCun, 2015) encodes "
    "raw class labels as numeric polarity codes: '1' (Negative) and '2' (Positive). "
    "These binary labels were originally constructed by the dataset authors from "
    "customer star ratings (1-star and 2-star reviews mapped to Negative; 4-star "
    "and 5-star reviews mapped to Positive; 3-star neutral reviews omitted)."
)

LABELLING_ASSUMPTIONS_DOC = (
    "Important Limitations & Assumptions: Star ratings are treated as proxy "
    "sentiment labels, not ground-truth linguistic sentiment. Reviews with 4 stars "
    "can still contain mixed complaints (e.g., great product quality but slow "
    "shipping), 1-2 star reviews may criticize logistics rather than the product, "
    "sarcasm can invert surface wording, and neutral 3-star reviews are excluded "
    "from this binary classification formulation."
)


def find_local_archive(explicit_path: Optional[str | Path] = None) -> Optional[Path]:
    """Return the first existing local dataset archive path, if available."""
    if explicit_path:
        candidate = Path(explicit_path)
        if candidate.is_file():
            return candidate
    for candidate in DEFAULT_ARCHIVE_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def extract_from_archive(
    archive_path: Path,
    output_csv: Path = DEFAULT_DATASET_PATH,
    sample_csv: Path = DEFAULT_BATCH_SAMPLE_PATH,
    max_rows: int = 90000,
    batch_sample_rows: int = 100,
) -> Tuple[Path, dict]:
    """Extract genuine Amazon reviews from ``archive-amazon reviews.zip``.

    Reads ``train.csv`` (without header: polarity, title, review_text) up to
    ``max_rows`` preserving natural missing titles and duplicates so the
    downstream preprocessing pipeline records authentic cleaning statistics.
    Also extracts ``batch_sample_rows`` unseen rows from ``test.csv`` for
    batch prediction testing.
    """
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as zf:
        members = zf.namelist()
        train_member = next((m for m in members if m.endswith("train.csv")), None)
        test_member = next((m for m in members if m.endswith("test.csv")), None)
        if not train_member:
            raise FileNotFoundError(
                f"Expected 'train.csv' inside {archive_path}, found: {members}"
            )

        rows_written = 0
        polarity_counts = {"1": 0, "2": 0}
        with zf.open(train_member, "r") as raw_in, open(
            output_csv, "w", encoding="utf-8", newline=""
        ) as out_f:
            reader = csv.reader(io.TextIOWrapper(raw_in, encoding="utf-8", errors="replace"))
            writer = csv.writer(out_f)
            writer.writerow(["polarity", "title", "review_text"])
            for row in reader:
                if rows_written >= max_rows:
                    break
                if len(row) < 3:
                    continue
                pol, title, body = row[0].strip(), row[1], row[2]
                if pol in polarity_counts:
                    polarity_counts[pol] += 1
                writer.writerow([pol, title, body])
                rows_written += 1

        sample_written = 0
        if test_member and batch_sample_rows > 0:
            with zf.open(test_member, "r") as raw_test, open(
                sample_csv, "w", encoding="utf-8", newline=""
            ) as out_sample:
                reader = csv.reader(
                    io.TextIOWrapper(raw_test, encoding="utf-8", errors="replace")
                )
                writer = csv.writer(out_sample)
                writer.writerow(["title", "review_text", "reference_sentiment"])
                for row in reader:
                    if sample_written >= batch_sample_rows:
                        break
                    if len(row) < 3:
                        continue
                    pol, title, body = row[0].strip(), row[1], row[2]
                    sentiment = "Positive" if pol == "2" else "Negative"
                    writer.writerow([title, body, sentiment])
                    sample_written += 1

    metadata = {
        "dataset_name": "ReviewLens Sentiment Dataset (Amazon Polarity subset)",
        "source_type": "Local Archive Extraction",
        "source_archive": str(archive_path.name),
        "benchmark_citation": (
            "Xiang Zhang, Junbo Zhao, Yann LeCun (2015). Character-level "
            "Convolutional Networks for Text Classification (NeurIPS 2015)."
        ),
        "raw_rows_extracted": rows_written,
        "raw_polarity_counts": {
            "1 (Negative)": polarity_counts["1"],
            "2 (Positive)": polarity_counts["2"],
        },
        "batch_sample_rows": sample_written,
        "output_csv": str(output_csv.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "labelling_method": LABELLING_METHOD_DOC,
        "labelling_assumptions": LABELLING_ASSUMPTIONS_DOC,
        "license_and_usage": (
            "Public academic/research benchmark dataset derived from SNAP Amazon "
            "product reviews; intended for non-commercial educational and ML research use."
        ),
    }
    DATASET_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_csv, metadata


def download_public_dataset(
    output_csv: Path = DEFAULT_DATASET_PATH,
    max_rows: int = 90000,
) -> Tuple[Path, dict]:
    """Fallback downloader fetching genuine Amazon Polarity data over HTTPS."""
    import requests

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    tmp_parquet = DATASET_DIR / "_temp_amazon_polarity.parquet"
    url = HF_PARQUET_URLS[0]
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    with open(tmp_parquet, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                fh.write(chunk)

    df = pd.read_parquet(tmp_parquet).head(max_rows)
    # HuggingFace amazon_polarity encodes label 0=Negative, 1=Positive; normalize to 1/2
    out_df = pd.DataFrame(
        {
            "polarity": df["label"].map({0: 1, 1: 2}),
            "title": df["title"],
            "review_text": df["content"],
        }
    )
    out_df.to_csv(output_csv, index=False, encoding="utf-8")
    try:
        os.remove(tmp_parquet)
    except OSError:
        pass

    metadata = {
        "dataset_name": "ReviewLens Sentiment Dataset (HuggingFace mirror subset)",
        "source_type": "HTTPS Download (fancyzhx/amazon_polarity)",
        "source_url": url,
        "raw_rows_extracted": int(len(out_df)),
        "labelling_method": LABELLING_METHOD_DOC,
        "labelling_assumptions": LABELLING_ASSUMPTIONS_DOC,
    }
    DATASET_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_csv, metadata


def ensure_dataset_available(
    archive_path: Optional[str | Path] = None,
    max_rows: int = 90000,
    allow_remote_download: bool = True,
) -> Tuple[Path, dict]:
    """Ensure ``dataset/reviewlens_reviews.csv`` exists, extracting or downloading if needed."""
    if DEFAULT_DATASET_PATH.is_file() and DATASET_META_PATH.is_file():
        meta = json.loads(DATASET_META_PATH.read_text(encoding="utf-8"))
        return DEFAULT_DATASET_PATH, meta

    found_zip = find_local_archive(archive_path)
    if found_zip is not None:
        return extract_from_archive(found_zip, max_rows=max_rows)

    if allow_remote_download:
        return download_public_dataset(max_rows=max_rows)

    raise FileNotFoundError(
        "No dataset found at dataset/reviewlens_reviews.csv and no local archive or "
        "remote download permitted. Place archive-amazon reviews.zip locally or "
        "run python -m ml.acquire_dataset."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire genuine ReviewLens polarity dataset.")
    parser.add_argument("--archive", type=str, default=None, help="Path to archive-amazon reviews.zip")
    parser.add_argument("--max-rows", type=int, default=90000, help="Number of genuine reviews to extract")
    parser.add_argument("--force", action="store_true", help="Re-extract even if dataset/reviewlens_reviews.csv exists")
    args = parser.parse_args()

    if args.force or not DEFAULT_DATASET_PATH.is_file():
        found_zip = find_local_archive(args.archive)
        if found_zip:
            path, meta = extract_from_archive(found_zip, max_rows=args.max_rows)
        else:
            path, meta = download_public_dataset(max_rows=args.max_rows)
    else:
        path, meta = ensure_dataset_available(args.archive, max_rows=args.max_rows)

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Dataset ready: {path} ({size_mb:.2f} MB)")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
