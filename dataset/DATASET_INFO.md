# Dataset Information — ReviewLens

## Source & Provenance
- **Project Dataset Name**: ReviewLens Sentiment Dataset (`dataset/reviewlens_reviews.csv`)
- **Underlying Benchmark Source**: Amazon Review Polarity (Zhang, Zhao & LeCun, 2015)
- **Original Archive Provided**: `archive-amazon reviews.zip` (`train.csv`, `test.csv`, `amazon_review_polarity_csv.tgz`)
- **Primary File**: `dataset/reviewlens_reviews.csv` (90,000 genuine customer product reviews extracted sequentially from `train.csv`, 38.20 MB)
- **Sample Unseen Batch File**: `dataset/sample_batch_reviews.csv` (100 genuine customer reviews extracted from `test.csv`)
- **Citation**: Xiang Zhang, Junbo Zhao, and Yann LeCun. *Character-level Convolutional Networks for Text Classification*. Advances in Neural Information Processing Systems (NeurIPS 2015).

## Schema (`dataset/reviewlens_reviews.csv`)
| Column | Type | Description |
| :--- | :--- | :--- |
| `polarity` | Integer (`1` or `2`) | Raw binary polarity code (`1` = Negative, `2` = Positive) |
| `title` | String | Review headline/summary (contains a small number of missing values handled during cleaning) |
| `review_text` | String | Full customer product review body |

## Labelling Methodology & Assumptions
1. **Explicit Label Mapping**: Numeric polarity labels are mapped to human-readable sentiment classes:
   - `1` $\rightarrow$ `Negative`
   - `2` $\rightarrow$ `Positive`
2. **Proxy Labelling Origin**: In the Amazon Review Polarity benchmark, binary polarity was derived by the original dataset authors from Amazon star ratings: **1-star and 2-star** reviews were grouped as `1` (Negative), **4-star and 5-star** reviews were grouped as `2` (Positive), and **3-star** reviews were excluded.
3. **Documented Limitations**:
   - Star ratings are an imperfect proxy for textual sentiment. A 4-star review may still criticize build quality or delivery delays, while a 1–2 star review may complain solely about shipping rather than the product itself.
   - Sarcasm and nuanced mixed reviews cannot be captured cleanly by a binary label.
   - Because 3-star neutral reviews were excluded from training data, the classifier produces binary `Positive` / `Negative` decisions (with probability scores indicating confidence on borderline/mixed text).

## License & Usage Restrictions
- Derived from the public Stanford SNAP / Amazon Reviews research benchmark.
- Intended strictly for **non-commercial educational, academic, and machine learning research purposes**.
- Do not redistribute for commercial exploitation or attempt to re-identify individual reviewers.
