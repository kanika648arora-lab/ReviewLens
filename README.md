# ReviewLens — Sentiment Intelligence

**ReviewLens** is a desktop Machine Learning application built with **Python**, **Tkinter**, **Scikit-learn**, **Pandas**, and **Matplotlib**. It classifies customer product reviews as **Positive** or **Negative** using a genuine **TF-IDF + Logistic Regression** classification pipeline trained on real labelled product review data and persisted via **Joblib**.

---

## Key Features

The **ReviewLens** desktop interface follows a minimal, high-contrast **Black & White** layout with four main sections in the sidebar:

1. **01 · Overview** — Summary KPI cards (Total Cleaned Reviews, Positive Reviews, Negative Reviews, Model Accuracy), a **Sentiment Distribution** chart, and a **Dataset Information** panel (dataset name, record counts, removed duplicates, missing records handled).
2. **02 · Review Analyzer** — Two integrated inference modes backed by the trained `models/sentiment_model.pkl` pipeline:
   - **Individual Review Analysis**: Large review input box, one-click sample reviews, `Analyze Review` & `Clear` controls, predicted sentiment badge, estimated positive probability bar, top contributing TF-IDF n-gram signals, and clickable session history.
   - **Batch CSV Analysis**: Upload any product review CSV (or load the included 100-review unseen test sample), validate schema/errors cleanly, run bulk predictions, search & filter results live, inspect full reviews, and **export predictions to CSV** (`reviewlens_batch_predictions.csv`).
3. **03 · Dataset Manager** — Step-by-step dataset loading (`dataset/reviewlens_reviews.csv`), schema inspection, preprocessing (`Missing Values Handled`, `Duplicate Removal`, `Label Mapping`, `Text Normalization`), Before-vs-After comparison card, raw/cleaned data preview, and cleaned CSV export (`reviewlens_reviews_cleaned.csv`).
4. **04 · Model Performance** — Live 80/20 hold-out evaluation KPIs (Accuracy, Precision, Recall, F1-Score), **Confusion Matrix** heatmap, **Evaluation Metrics Comparison** chart, pipeline configuration summary, per-class classification report, and one-click non-blocking **Model Retraining**.

---

## Dataset Source, Labelling Method & Assumptions

### Dataset Source
- **ReviewLens Dataset**: `dataset/reviewlens_reviews.csv` (90,000 genuine customer product reviews, 38.20 MB).
- **Underlying Benchmark Source**: **Amazon Review Polarity** benchmark (*Xiang Zhang, Junbo Zhao, and Yann LeCun, NeurIPS 2015*).
- **Local Acquisition Source**: Extracted sequentially from `train.csv` inside the genuine `archive-amazon reviews.zip` archive (`test.csv` also supplies the 100 unseen test reviews in `dataset/sample_batch_reviews.csv`).
- **Stored Project Files**:
  - `dataset/reviewlens_reviews.csv` — 90,000 genuine customer reviews extracted from `train.csv` (38.20 MB).
  - `dataset/sample_batch_reviews.csv` — 100 unseen genuine customer reviews extracted from `test.csv` for testing Batch CSV Analysis.
  - `dataset/DATASET_INFO.md` — Full schema and provenance reference.
- **License & Usage Restrictions**: Derived from the public Stanford SNAP / Amazon Reviews research benchmark. Intended strictly for **non-commercial educational, academic, and machine learning research purposes**.

### Labelling Method & Documented Assumptions
1. **Explicit Mapping**: Raw rows use numeric polarity codes `1` and `2`, which are explicitly mapped during preprocessing:
   - `1` $\rightarrow$ `Negative`
   - `2` $\rightarrow$ `Positive`
2. **Rating-Proxy Origin**: In the underlying Amazon Review Polarity benchmark, binary labels were constructed by the benchmark authors from customer star ratings: **1–2 stars** were assigned polarity `1` (Negative), **4–5 stars** were assigned polarity `2` (Positive), and **3-star** reviews were excluded.
3. **Documented Assumptions & Limitations**:
   - Star ratings are imperfect proxies for textual sentiment — 4-star reviews frequently mention flaws ("great audio, slow shipping"), and 1–2 star reviews may reflect delivery/packaging issues rather than product defects.
   - Sarcasm and nuanced mixed reviews are forced into binary classes.
   - Because 3-star neutral reviews were excluded from training, the classifier outputs binary `Positive` or `Negative` labels alongside continuous confidence probabilities (`predict_proba`).

---

## Download & Dataset Acquisition Instructions

If `dataset/reviewlens_reviews.csv` is not already present (or if you want to re-extract from your local archive):

```bash
# Option 1: Extract from local archive-amazon reviews.zip (or pass --archive "path/to/archive.zip")
python -m ml.acquire_dataset --force --max-rows 90000

# Option 2: Download from public Hugging Face mirror (if no local zip is present)
python -m ml.acquire_dataset
```

---

## Model Training Instructions

To preprocess the dataset, split into **80% training / 20% testing** (stratified), train the Scikit-learn `Pipeline(TfidfVectorizer + LogisticRegression)`, evaluate performance, and save `models/sentiment_model.pkl`:

```bash
python -m ml.train_model
```

Saved artifacts:
- `models/sentiment_model.pkl` — Compressed Joblib Scikit-learn pipeline (`0.92 MB`)
- `models/evaluation_metrics.json` — Full metrics, confusion matrix, classification report, and dataset cleaning audit

---

## Observed Evaluation Results (80% / 20% Split)

Evaluated on **17,992** stratified unseen hold-out reviews (after cleaning **90,000** raw records $\rightarrow$ **89,957** cleaned records: **43** duplicate reviews removed, **5** missing titles filled; **46,262** Positive / **43,695** Negative):

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **Train / Test Split** | **71,965 / 17,992** | Stratified 80% / 20% (`random_state=42`) |
| **Accuracy** | **91.77%** | Overall test set classification accuracy |
| **Precision (Positive)** | **91.78%** | Positive predictive value |
| **Recall (Positive)** | **92.27%** | Positive sensitivity / capture rate |
| **F1-Score (Positive)** | **92.02%** | Harmonic mean of precision and recall |

### Confusion Matrix (`[Negative, Positive]`)

| Actual \ Predicted | Predicted Negative | Predicted Positive |
| :--- | :---: | :---: |
| **Actual Negative (8,739)** | **7,974** (91.2%) | **765** (8.8%) |
| **Actual Positive (9,253)** | **715** (7.7%) | **8,538** (92.3%) |

---

## Setup & Running the Application

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch ReviewLens**:
   ```bash
   python app.py
   ```
3. **Run automated tests**:
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## Project Structure

```text
ReviewLens/
├── app.py                        # Tkinter desktop entry point
├── requirements.txt              # Python package dependencies
├── README.md                     # Documentation & evaluation report
├── dataset/
│   ├── reviewlens_reviews.csv    # 90,000 genuine customer product reviews
│   ├── sample_batch_reviews.csv  # 100 unseen test reviews for Batch CSV mode
│   ├── dataset_metadata.json     # Acquisition metadata
│   └── DATASET_INFO.md           # Schema, labelling notes & license info
├── models/
│   ├── sentiment_model.pkl       # Joblib-saved TF-IDF + Logistic Regression pipeline
│   └── evaluation_metrics.json   # Saved 80/20 test evaluation & cleaning audit
├── ml/
│   ├── acquire_dataset.py        # Archive extractor & public dataset downloader
│   ├── preprocessing.py          # Validation, cleaning, deduplication & label mapping
│   ├── train_model.py            # 80/20 split training, evaluation & Joblib export
│   └── predictor.py              # Single & batch inference + signal attribution
├── ui/
│   ├── theme.py                  # Monochrome Black & White theme tokens & ttk styles
│   ├── widgets.py                # Sidebar, black headers/footers, KPI & section cards
│   ├── views_overview.py         # 01 Overview dashboard & Sentiment Distribution chart
│   ├── views_analyzer.py         # 02 Single & Batch CSV Review Analyzer
│   ├── views_dataset.py          # 03 Dataset Manager (upload, clean, inspect, export)
│   ├── views_performance.py      # 04 Model Performance (retrain, CM & metrics charts)
│   └── dialogs.py                # Settings & System Information modal
└── tests/
    └── test_pipeline.py          # Preprocessing, model inference, batch & UI tests
```
