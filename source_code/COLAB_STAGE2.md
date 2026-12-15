# Stage 2 in Google Colab

1. Select **Runtime > Change runtime type > GPU**. Upload this project (source_code including processed data, mappings, tokenizer and scripts). Do not upload `.venv` or local model weights. Extract to `/content/IntentBot`.
2. Run:
```python
%cd /content/IntentBot
!pip install torch transformers scikit-learn pandas numpy psutil joblib threadpoolctl safetensors
!python source_code/train_distilbert.py --smoke
```
3. Verify `source_code/stage2_results/distilbert_smoke/metrics.json` contains `save_reload_passed: true`. Smoke uses only 64 training and 64 validation rows; its scores are NOT formal results. The classification head is freshly initialized on each run.
4. Run the full experiment from the pretrained model:
```python
!python source_code/train_distilbert.py 2>&1 | tee source_code/stage2_results/distilbert_console.log
```
5. The full run uses 15000 training rows, 3000 validation rows, 3 epochs, batch 16, length 64, AdamW 2e-5, weight decay 0.01, seed 42, full precision. Best validation macro F1 selects the checkpoint; ties retain the earlier epoch. Only then is the test set evaluated. OOS is never used for classifier training.
6. For same-machine comparison, run `train_baseline.py` and `benchmark_stage2.py` in this Colab session. Archive any existing `stage2_results/baseline` and `local_models/baseline` first; scripts refuse to overwrite completed results. Benchmark uses CPU for both models, four threads, raw text to probabilities, batch 16, 4500 test rows, one warmup batch and three repetitions. Do not compare local Mac timing against Colab GPU timing.
7. Download `source_code/stage2_results` and save `local_models/distilbert` separately (for example on Drive). Model weights must NOT go into the course source ZIP. Existing results and weights are not overwritten by the same completed run.

Pretrained source: `distilbert/distilbert-base-uncased`, revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. Default download is Hugging Face. If your network requires a mirror, set `HF_ENDPOINT` before Python starts and disclose this source in the report. Tokenizer and processed arrays are reused from Stage 1 and checked for agreement.

If MPS fails locally, retain the failure log and retry smoke explicitly with `--device cpu`. A full CPU run is slower. Never substitute smoke scores or random-initialization scores for fine-tuning results.
