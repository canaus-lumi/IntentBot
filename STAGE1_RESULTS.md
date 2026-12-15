# Stage 1 Execution Results

All 8 code cells executed successfully. Four PNG charts were visually inspected and their 300 DPI metadata checked. No model training or application development was performed.

## Official Split Counts
- train: 15,000 rows; encoded shape (15000, 64)
- val: 3,000 rows; encoded shape (3000, 64)
- test: 4,500 rows; encoded shape (4500, 64)
- oos_train: 100 rows; encoded shape (100, 64)
- oos_val: 100 rows; encoded shape (100, 64)
- oos_test: 1,000 rows; encoded shape (1000, 64)

Total: 23,700 samples; 22,500 known-intent samples across 150 classes and 1,200 OOS samples. Each known intent has 100 training, 20 validation and 30 test samples.

## Data Quality Check

Missing cells, blank texts, blank labels, within-split duplicate pairs, OOS label mismatches and control-character anomalies: all zero.

Five distinct exact texts occur across official splits (10 rows); four have conflicting intent labels. The case/whitespace-normalized audit finds the same counts. Three overlaps are train/validation and two are train/test. All are documented in statistics/*overlaps.csv and *conflicts.csv. Original rows and split memberships are preserved; this avoids introducing new leakage but does not eliminate pre-existing benchmark overlap. Future evaluations should disclose it and may additionally report overlap-excluded evaluation metrics without altering the primary official benchmark.

## Representation Check

Known intent IDs: 0–149, fitted only on training labels. OOS sentinel: -1. Input IDs and attention masks have length 64; all padding masks and exported row/label alignment were checked. No samples were truncated. No learned preprocessing was fitted on validation/test data.

## Environment and Limitations

Python dependencies are recorded in requirements-lock.txt. The Hugging Face origin was unresponsive; tokenizer assets were retrieved from the hf-mirror.com mirror of distilbert/distilbert-base-uncased. Files and SHA-256 provenance are saved locally. No model weights were loaded. The tokenizer mirror content was used successfully, but not independently compared against an accessible origin response.

## Rerun

From the project root: `.venv/bin/python source_code/run_notebook.py`. Alternatively select the virtual environment in Jupyter and run all notebook cells. Local tokenizer assets permit offline reruns.

## File Inventory

- `.gitignore`
- `README.md`
- `application/README.md`
- `source_code/01_data_preprocessing.ipynb`
- `source_code/data/processed/id2label.json`
- `source_code/data/processed/label2id.json`
- `source_code/data/processed/oos_test.csv`
- `source_code/data/processed/oos_test_encoded.npz`
- `source_code/data/processed/oos_train.csv`
- `source_code/data/processed/oos_train_encoded.npz`
- `source_code/data/processed/oos_val.csv`
- `source_code/data/processed/oos_val_encoded.npz`
- `source_code/data/processed/test.csv`
- `source_code/data/processed/test_encoded.npz`
- `source_code/data/processed/tokenizer/tokenizer.json`
- `source_code/data/processed/tokenizer/tokenizer_config.json`
- `source_code/data/processed/train.csv`
- `source_code/data/processed/train_encoded.npz`
- `source_code/data/processed/val.csv`
- `source_code/data/processed/val_encoded.npz`
- `source_code/data/raw/data_full.json`
- `source_code/data/raw/distilbert_tokenizer/config.json`
- `source_code/data/raw/distilbert_tokenizer/tokenizer.json`
- `source_code/data/raw/distilbert_tokenizer/tokenizer_config.json`
- `source_code/data/raw/tokenizer.json`
- `source_code/figures/01_split_sizes.png`
- `source_code/figures/02_intent_distribution.png`
- `source_code/figures/03_text_length.png`
- `source_code/figures/04_known_vs_oos.png`
- `source_code/requirements-lock.txt`
- `source_code/requirements.txt`
- `source_code/run_notebook.py`
- `source_code/statistics/audit_text_cross_split_overlaps.csv`
- `source_code/statistics/audit_text_label_conflicts.csv`
- `source_code/statistics/duplicate_rows.csv`
- `source_code/statistics/intent_distribution.csv`
- `source_code/statistics/length_statistics.csv`
- `source_code/statistics/provenance.json`
- `source_code/statistics/quality_checks.json`
- `source_code/statistics/split_summary.csv`
- `source_code/statistics/text_cross_split_overlaps.csv`
- `source_code/statistics/text_label_conflicts.csv`
- `source_code/statistics/truncation_counts.csv`