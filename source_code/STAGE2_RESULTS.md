# Stage 2 Results — IntentBot

## Status

Completed the traditional baseline, separate DistilBERT smoke test, full three-epoch fine-tuning, official validation/test evaluation, OOS score exports, and same-CPU inference comparison. No chatbot, website, LSTM, agent or rejection threshold was developed. Smoke scores are not formal results.

## Hardware and Software Checks

Apple M5, 16 GiB unified RAM; approximately 3.09 GiB available at the initial host check. CUDA is unavailable. MPS is built and available outside the restricted sandbox. The sandbox falsely reported MPS unavailable; the host check and actual smoke/full training confirm access. Baseline used CPU (four numerical-library threads); DistilBERT training used MPS. No MPS fallback or out-of-memory error occurred.

```json
{
  "platform": "macOS-26.6.2-arm64-arm-64bit-Mach-O",
  "processor": "arm",
  "machine": "arm64",
  "python": "3.14.6",
  "packages": {
    "torch": "2.15.0",
    "transformers": "5.27.1",
    "scikit-learn": "1.10.0",
    "pandas": "3.1.2",
    "numpy": "2.5.5"
  },
  "memory_total": 17179869184,
  "memory_available": 3317661696,
  "cuda": false,
  "mps_built": true,
  "mps_available": true
}
```

## Pretrained Model and Tokenizer Checks

Model: distilbert/distilbert-base-uncased; pinned revision 12040accade4e8a0f71eabdb258fecc2e7e948be. Official API timed out; mirror API returned HTTP 429. The mirror resolve URL succeeded and redirected to the Hugging Face storage backend. An interrupted transfer was resumed. The downloaded weight SHA-256 matches the response linked ETag: 5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063 (267954768 bytes). Provenance is recorded in stage2_results/model_provenance.json.

The Stage 1 tokenizer is reused locally. Its 30522-token vocabulary agrees with the encoder; retokenized training/validation examples exactly match the saved arrays. The model's masked-language-model head is intentionally replaced by a new 150-class classification head; missing classifier and unused MLM-head messages are expected. Successful forward/backward and save/reload tests establish compatibility for the installed versions.

References: [model repository](https://huggingface.co/distilbert/distilbert-base-uncased), [official model config](https://huggingface.co/distilbert/distilbert-base-uncased/raw/main/config.json), [PyTorch MPS documentation](https://docs.pytorch.org/docs/main/notes/mps.html).

## Model A Method and Actual Parameters

TF-IDF: word unigrams/bigrams, sublinear term frequency, other Scikit-learn defaults. Fit on 15000 known-intent training texts only. Logistic Regression: LBFGS, max_iter=1000, seed=42, C candidates 1 and 4, four BLAS threads. Best validation macro F1 selects C=4. No refit on validation/test. C=1 converged in 21 iterations; C=4 in 35. Scikit-learn 1.10 emits a C-deprecation warning (future equivalent alpha=1/C); it does not affect this completed run. Version lock and warnings are preserved.

## Model B Method and Actual Parameters

150 labels, max_length=64, batch_size=16, epochs=3, learning_rate=2e-5, AdamW, weight_decay=0.01, CrossEntropyLoss, seed=42, float32, no scheduler. Only known-intent train rows enter classifier training. Shuffle seed is fixed; GPU bitwise determinism is not guaranteed. Best validation macro F1 selects the checkpoint (earlier epoch wins ties). Test and OOS inference occur after selection. OOS rows retain true label -1 and are never forced into the loss.

The separate smoke test used 64 train and 64 validation rows, one epoch, and checked finite loss and checkpoint reload. The formal experiment restarted from the original pretrained encoder, not smoke weights.

## Full Training Log

Full console output: source_code/stage2_results/distilbert_console.log. Machine-readable per-epoch values: distilbert/training_history.csv.

| Epoch | Train loss | Validation loss | Validation accuracy | Validation macro F1 | Fit seconds |
|---|---:|---:|---:|---:|---:|
| 1 | 3.093339 | 1.074840 | 0.897000 | 0.892960 | 122.834 |
| 2 | 0.566472 | 0.304835 | 0.951000 | 0.950473 | 123.471 |
| 3 | 0.155717 | 0.206167 | 0.956667 | 0.956326 | 123.878 |

Selected epoch: 3.

## Official Evaluation Results

| Model | Split | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|
| TF-IDF + LR | val | 0.901667 | 0.910098 | 0.901667 | 0.901635 |
| TF-IDF + LR | test | 0.906222 | 0.910653 | 0.906222 | 0.905609 |
| DistilBERT | val | 0.956667 | 0.959787 | 0.956667 | 0.956326 |
| DistilBERT | test | 0.952444 | 0.955084 | 0.952444 | 0.952254 |

## Training Time and Model Size

Baseline TF-IDF fit: 0.097 s; selected LR fit: 7.289 s; TF-IDF plus both candidate fits: 11.640 s (excludes validation scoring and serialization).

DistilBERT training batches: 370.182 s; training plus epoch validation/checkpoint saving: 389.025 s. Initial pretrained loading, final evaluation and benchmark are excluded. Training hardware differs between the models, so these durations are operational costs, not a controlled speed ratio.

Baseline saved bundle: 37,756,175 bytes; DistilBERT saved bundle: 269,015,091 bytes. These include the vectorizer/tokenizer, configuration and mappings; pretrained download and smoke checkpoint are excluded.

## Same-Hardware Inference Check

Both models: same host CPU, four threads, 4500 unchanged test texts in order, batch 16, one 16-row warmup, three measured runs. Timing includes raw-text vectorization/tokenization, forward computation and probabilities, but excludes loading and file writes. Runs are sequential. Actual repeated times are in inference_benchmark.json.

| Model | Median total seconds | Milliseconds/sample |
|---|---:|---:|
| baseline | 0.061832 | 0.013740 |
| distilbert | 19.523625 | 4.338583 |

## Prediction Exports and Data Integrity

Each model exports val/test/oos_val/oos_test prediction CSVs with source_index, original text, true intent/ID, predicted intent/ID and maximum probability. Matching NPZ files contain all 150 class probabilities, class IDs and source indices. OOS maximum probabilities are uncalibrated closed-set scores for Stage 3; no OOS detection metric or threshold is claimed.

Official splits remain unchanged. The five cross-split duplicated texts (10 rows) and four conflicting-label texts are preserved in Stage 1 statistics CSVs and displayed in both notebooks. No test row is removed to improve metrics. These results include the original benchmark overlap; overlap-excluded sensitivity evaluation remains a later task. Stage 1 file hashes, exported metric recomputation, probability sums, row order, labels, bundle sizes and baseline reload predictions are checked by verify_stage2.py.

## Saved Models and Reproduction

- local_models/baseline/: classifier.joblib, tfidf.joblib, label mappings.
- local_models/distilbert/: best model.safetensors, config, tokenizer, label mappings.
- local_models/distilbert_smoke/: separate smoke-only checkpoint.
- local_models/pretrained/: downloaded original encoder weights (not trained classifier).

Run notebooks 02_baseline.ipynb and 03_distilbert.ipynb to inspect preserved results. Their companion scripts implement the full experiments; completed results are protected from accidental overwrite. For a fresh run archive the corresponding Stage 2 result/model directories first. See COLAB_STAGE2.md for GPU steps. stage2_requirements-lock.txt records this local environment; Colab installs its platform-compatible dependencies and records its own environment.

Use source_code/package_submission.py for a source-only ZIP: local_models and weight files are excluded. Keep weights separately and provide a download link for final course submission when required.

Both new notebooks were executed successfully (6 code cells each), with saved outputs and no cell errors. Training was executed by the companion scripts; notebook reruns inspect those completed results instead of retraining silently.

## Remaining Tasks

No required Stage 2 training/evaluation task remains. Later stages may add overlap sensitivity analysis and an OOS rejection threshold. No deployment work was started.

## New File Inventory

- `source_code/02_baseline.ipynb`
- `source_code/03_distilbert.ipynb`
- `source_code/COLAB_STAGE2.md`
- `source_code/benchmark_stage2.py`
- `source_code/package_submission.py`
- `source_code/run_stage2_notebooks.py`
- `source_code/stage2_common.py`
- `source_code/stage2_requirements-lock.txt`
- `source_code/stage2_requirements.txt`
- `source_code/stage2_results/baseline/metrics.json`
- `source_code/stage2_results/baseline/oos_test_predictions.csv`
- `source_code/stage2_results/baseline/oos_test_probabilities.npz`
- `source_code/stage2_results/baseline/oos_val_predictions.csv`
- `source_code/stage2_results/baseline/oos_val_probabilities.npz`
- `source_code/stage2_results/baseline/test_predictions.csv`
- `source_code/stage2_results/baseline/test_probabilities.npz`
- `source_code/stage2_results/baseline/val_predictions.csv`
- `source_code/stage2_results/baseline/val_probabilities.npz`
- `source_code/stage2_results/baseline_console.log`
- `source_code/stage2_results/benchmark_console.log`
- `source_code/stage2_results/distilbert/environment.json`
- `source_code/stage2_results/distilbert/metrics.json`
- `source_code/stage2_results/distilbert/oos_test_predictions.csv`
- `source_code/stage2_results/distilbert/oos_test_probabilities.npz`
- `source_code/stage2_results/distilbert/oos_val_predictions.csv`
- `source_code/stage2_results/distilbert/oos_val_probabilities.npz`
- `source_code/stage2_results/distilbert/settings.json`
- `source_code/stage2_results/distilbert/test_predictions.csv`
- `source_code/stage2_results/distilbert/test_probabilities.npz`
- `source_code/stage2_results/distilbert/training_history.csv`
- `source_code/stage2_results/distilbert/val_predictions.csv`
- `source_code/stage2_results/distilbert/val_probabilities.npz`
- `source_code/stage2_results/distilbert_console.log`
- `source_code/stage2_results/distilbert_smoke/environment.json`
- `source_code/stage2_results/distilbert_smoke/metrics.json`
- `source_code/stage2_results/distilbert_smoke/settings.json`
- `source_code/stage2_results/distilbert_smoke/training_history.csv`
- `source_code/stage2_results/distilbert_smoke_console.log`
- `source_code/stage2_results/environment.json`
- `source_code/stage2_results/environment_host.json`
- `source_code/stage2_results/inference_benchmark.json`
- `source_code/stage2_results/model_provenance.json`
- `source_code/stage2_results/notebook_execution.log`
- `source_code/stage2_results/stage1_hashes.json`
- `source_code/stage2_results/stage1_integrity.json`
- `source_code/stage2_results/verification.json`
- `source_code/train_baseline.py`
- `source_code/train_distilbert.py`
- `source_code/verify_stage2.py`
- `STAGE2_RESULTS.md`
- `local_models/` (weights excluded from submission)
- `.gitignore` updated to exclude local_models.
