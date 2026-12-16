---
title: IntentBot
emoji: 💬
colorFrom: pink
colorTo: purple
sdk: static
app_file: index.html
models:
  - canaus821/IntentBot
---
# IntentBot · browser edition

Try English intent recognition with the project's trained TF-IDF logistic regression and a row-wise int8 export of its fine-tuned DistilBERT. The models run in your browser. The first load of each model transfers its weights. Local tools and templates do not require an account or API key. External services are illustrative. This edition does not collect provider credentials or offer remote LLM generation.

[Full app, experiments and setup](https://github.com/canaus-lumi/IntentBot) · [Original model weights](https://huggingface.co/canaus821/IntentBot)

Browser tokenization and quantization can change individual predictions. Reported course metrics use the original Python models.
