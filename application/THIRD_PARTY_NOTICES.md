# Third-party data and model notices

## CLINC150 / oos-eval

- Source: https://github.com/clinc/oos-eval
- Original authors: Stefan Larson et al., *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*, EMNLP-IJCNLP 2019, https://aclanthology.org/D19-1131/.
- License: Creative Commons Attribution 3.0 Unported (CC BY 3.0), https://creativecommons.org/licenses/by/3.0/ ; upstream license: https://github.com/clinc/oos-eval/blob/master/LICENSE .
- The original `source_code/data/raw/data_full.json` is retained. Processed CSV/NPZ data, label maps, statistics, saved predictions, figures, notebook outputs and reports contain derived data and/or excerpts. IntentBot adds preprocessing, encoding, model evaluation and visualizations; original dataset splits and labels were retained. See `source_code/statistics/provenance.json` for source and SHA-256.

## DistilBERT base model / tokenizer

- Model and tokenizer source: https://huggingface.co/distilbert/distilbert-base-uncased
- Sanh et al., *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*, 2019, https://arxiv.org/abs/1910.01108.
- Upstream model card lists Apache License 2.0; a license copy is provided in `licenses/Apache-2.0.txt`. Tokenizer files obtained via the documented mirror are retained as originally used; their provenance and hashes are recorded in the Stage 1 artifacts. The mirror files were not independently checked against the original host.
- Fine-tuned weights and baseline serialized models are not included. Review upstream notices and model licensing before publishing the trained bundles separately.

This notice does not select a license for the original IntentBot project code. Check team and course requirements before making the repository public.
