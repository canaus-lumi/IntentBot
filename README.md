<div align="center">

# IntentBot

**Reliable and Efficient Intent Recognition for Intelligent Service Routing**

CUHK · IERG4320 / IEMS5726A · Data Science in Practice

![Python](https://img.shields.io/badge/Python-3.14.6-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-DistilBERT-EE4C2C) ![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688) ![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)

[Overview](#overview) · [Demo](#application-demo) · [Experiments](#experimental-results) · [Quick Start](#quick-start) · [References](#references)

</div>

## Overview

IntentBot is an English task-oriented assistant that identifies user intent, rejects uncertain requests and routes accepted requests to an appropriate response or service. Rather than sending every request to a large language model (LLM), it uses locally trained classifiers to determine whether and how a request should be handled.

The project investigates three related questions: how accurately lightweight classifiers recognize intent, how reliably they reject out-of-scope (OOS) requests, and how adaptive computation can reduce classification overhead. A service-aware application demonstrates these methods through natural-language responses, working local tools and explicit external-service routing cards.

| 150 | 95.24% | 35.55% |
| :---: | :---: | :---: |
| Known intent classes | DistilBERT closed-set test accuracy | Adaptive routing batch CPU time reduction |

The accuracy and timing figures refer to the offline experiments described below, not to end-to-end LLM response performance.

![IntentBot V2 chat interface](docs/screenshots/01-chat.png)

## Application Demo

The Streamlit interface provides four views: **Chat**, **Model Arena**, **Intent Explorer** and **Model Evaluation**. Chat supports session-local conversation history, Markdown, model switching, prediction inspection and streaming responses in the local classification modes. Arena compares predictions and responses across three modes; correctness is displayed only when a reference label is available.

| Service routing | Working shopping list |
| :---: | :---: |
| ![External service routing card](docs/screenshots/02-service-card.png) | ![SQLite shopping list](docs/screenshots/03-shopping-list.png) |
| **Intent Explorer** | **Model Arena** |
| ![Intent Explorer](docs/screenshots/04-intent-explorer.png) | ![Model Arena](docs/screenshots/06-model-arena.png) |

<details>
<summary>Model Evaluation dashboard</summary>

![Model Evaluation](docs/screenshots/05-model-evaluation.png)

</details>

### Service-aware dispatching

All 150 known intent labels are covered by a structured [intent registry](application/intent_registry.json). Each entry contains application-defined service metadata and representative examples drawn only from the training split.

| Response path | Intent classes | Share | Behavior |
|---|---:|---:|---|
| LLM generation | 39 | 26.0% | Generate a natural-language response |
| Local tools | 4 | 2.7% | Calculator, current time and shopping list |
| Service cards | 107 | 71.3% | Identify the required service and show its connection status |
| **Total** | **150** | **100%** | |

In local classification modes, 111 of 150 known classes (74%) can follow their configured handling path without an LLM call. This is a **class-level coverage statistic**, not a measured traffic share or completed-task rate. External banking, booking and device services are not connected; cards never claim that an external action has been executed.

### Observed live behavior

| Example request | Observed result | API calls / tokens | End-to-end time |
|---|---|---:|---:|
| What is 7 x 7? | Calculator: 49 | 0 / 0 | 45.51 ms |
| What time is it in London? | Current time, Europe/London | 0 / 0 | 17.86 ms |
| Add milk to my shopping list. | SQLite write | 0 / 0 | 18.44 ms |
| What is on my shopping list? | Read stored list | 0 / 0 | 19.43 ms |
| Remove milk from my shopping list. | SQLite deletion | 0 / 0 | 18.70 ms |
| Book a flight to Tokyo. | Service card: Not Connected | 0 / 0 | 16.41 ms |
| Explain quantum entanglement. | Adaptive: rejected | 0 / 0 | 36.00 ms |
| Tell me a joke. | Generated reply | 1 / 629 | 7.97 s |
| TypeScript compiler plugin request | Pure LLM: OOS rejected | 1 / 1,732 | 15.23 s |

These are individual functional smoke measurements from the V2 live demo, using `qwen3.5-flash` for remote generation. They are not repeated or paired latency benchmarks. The last request was rejected after an LLM call; local rejection avoids that call entirely.

## Dataset and Representation

The project uses [CLINC150](https://github.com/clinc/oos-eval), introduced by Larson et al. (2019), with 150 known intents across ten domains and separate OOS examples.

| Split | In-scope (ID) | OOS | Total |
|---|---:|---:|---:|
| Train | 15,000 | 100 | 15,100 |
| Validation | 3,000 | 100 | 3,100 |
| Test | 4,500 | 1,000 | 5,500 |
| **Total** | **22,500** | **1,200** | **23,700** |

![Dataset split sizes](source_code/figures/01_split_sizes.png)

- Preserve the official split and fit label mappings and TF-IDF vocabulary on known training data only. OOS is not a trained classifier class.
- Audit missing values, empty texts, duplicate text-label pairs and cross-split overlaps. No missing or empty entries or within-split duplicate pairs were found; five cross-split repeated texts and four conflicting-label texts were retained and documented. An overlap sensitivity analysis accompanies the evaluation.
- Encode text for DistilBERT using input IDs, attention masks and a maximum length of 64 tokens. No original dataset examples required truncation under the recorded tokenizer.
- Use normalized, attention-mask mean-pooled DistilBERT representations for the offline semantic detector. Class references are computed from the 15,000 known training examples only.

[Preprocessing notebook](source_code/01_data_preprocessing.ipynb) · [Quality audit](source_code/statistics/quality_checks.json) · [Stage 1 report](STAGE1_RESULTS.md)

## Methodology

### Traditional baseline and deep learning

The traditional baseline uses TF-IDF features and Logistic Regression; validation macro-F1 selects `C=4` from the two tested settings. The deep learning model fine-tunes all parameters of `distilbert-base-uncased` with a 150-class classification head.

| Training setting | Value |
|---|---|
| Device | Apple M5 / MPS |
| Epochs / batch size | 3 / 16 |
| Learning rate | 2e-5 |
| Optimizer / weight decay | AdamW / 0.01 |
| Loss / random seed | Cross-entropy / 42 |
| Maximum sequence length | 64 tokens |

```mermaid
flowchart LR
    A[Input text] --> B[Tokenizer and attention mask]
    B --> C[6 Transformer encoder layers]
    C --> D[First-token representation]
    D --> E[Classification head]
    E --> F[150 logits and softmax]
```

[Baseline notebook](source_code/02_baseline.ipynb) · [DistilBERT notebook](source_code/03_distilbert.ipynb) · [Training report](STAGE2_RESULTS.md)

### Rejection and adaptive routing

Maximum softmax probability (MSP) provides a rejection score, not a calibrated guarantee of correctness. The standalone Logistic Regression and DistilBERT acceptance thresholds are 0.269 and 0.844 respectively, selected on validation data. Adaptive Routing uses Logistic Regression first: accept directly when MSP is at least 0.773; otherwise run DistilBERT and apply its original 0.844 threshold.

The routing threshold was selected by minimizing DistilBERT calls subject to validation correct-ID acceptance and OOS recall being no more than one percentage point below the DistilBERT-only reference.

### Runtime architecture

```mermaid
flowchart TD
    U[Chat or Model Arena] --> A[FastAPI]
    A --> D[Deep Learning: DistilBERT]
    A --> R[Adaptive: Logistic Regression]
    A --> P[Pure LLM: joint classification and reply]
    R --> H{MSP at least 0.773?}
    H -- Yes --> S[Service Dispatcher]
    H -- No --> D
    D --> G{MSP at least 0.844?}
    G -- Yes --> S
    G -- No --> X[Local rejection: zero provider calls]
    P --> V{Valid known label?}
    V -- Yes --> S
    V -- OOS --> Y[Discard reply and reject]
    V -- Invalid --> Z[Validation error: no execution]
    S --> L[LLM generation or reuse joint reply]
    S --> T[Local tool execution]
    S --> K[External service card: Not Connected]
```

| UI mode | Classification | Response policy |
|---|---|---|
| Deep Learning (default) | Fine-tuned DistilBERT | OOS gate, then dispatcher |
| Adaptive Routing | LR → DistilBERT when needed | Same dispatcher |
| Pure LLM | One joint remote classification and reply call | Validate label, then dispatcher; reuse generated text only for language intents |

FastAPI loads saved classifiers once. Rejected local requests never reach generation or tools. Pure LLM incurs its initial provider call even if the result is OOS. Shopping-list state is scoped by conversation; Arena uses separate namespaces for each model to avoid duplicate mutations.

[Service routing architecture](docs/SERVICE_ROUTING.md)

## Experimental Results

### 1. Full test set: intent classification and adaptive routing

All results below use the official 4,500 ID and 1,000 OOS test examples. ID accuracy and macro-F1 are calculated before rejection; OOS recall and F1 treat OOS rejection as positive.

| Metric | TF-IDF + LR | DistilBERT | Adaptive |
|---|---:|---:|---:|
| ID accuracy | 90.62% | **95.24%** | 95.11% |
| ID macro-F1 | 90.56% | **95.23%** | 95.08% |
| OOS recall | 85.40% | **90.30%** | 89.70% |
| OOS F1 | 68.68% | 75.03% | **75.57%** |
| Correct ID acceptance | 82.40% | 87.67% | **88.04%** |
| DistilBERT call rate | 0% | 100% | 60.49% |
| Median CPU time (5,500 requests) | 0.092 s | 25.333 s | 16.328 s |

![Adaptive routing accuracy and latency](source_code/adaptive_routing/figures/04_accuracy_latency.png)

Adaptive Routing bypasses DistilBERT for 2,173 of 5,500 requests and reduces measured batch CPU time by 35.55% relative to DistilBERT alone, with a 0.13 percentage-point decrease in closed-set accuracy and a 0.60-point decrease in OOS recall. Timing uses four CPU threads, batches of 16, warmup and the median of three runs; it excludes remote generation. The result does not imply an equivalent improvement in interactive chat latency.

The second stage corrected and accepted 139 baseline ID errors, but 20 incorrect high-confidence ID predictions bypassed it. OOS false accepts increased from 97 to 103.

[Evaluation notebook](source_code/04_evaluation.ipynb) · [Adaptive routing report](source_code/adaptive_routing/ADAPTIVE_ROUTING_RESULTS.md)

### 2. Uncertainty estimation

Six detectors were evaluated on the same frozen DistilBERT model: MSP, margin, entropy, energy, semantic similarity and a hybrid score. Thresholds maximize balanced accuracy on the validation split. The original MSP operating point is retained as a reference.

| Detector | AUROC | OOS recall | OOS F1 | ID acceptance | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Original MSP | 95.54% | 90.30% | 75.03% | 88.80% | 89.55% |
| MSP (reselected) | 95.54% | 90.30% | 75.06% | 88.82% | 89.56% |
| Margin | 94.34% | 88.30% | 75.24% | 89.69% | 88.99% |
| Entropy | 96.44% | 88.40% | 79.50% | 92.44% | 90.42% |
| Energy | **96.88%** | 88.90% | 81.04% | 93.22% | **91.06%** |
| Semantic | 96.53% | 85.50% | **81.82%** | 94.78% | 90.14% |
| Hybrid | 96.40% | 83.70% | 80.95% | 94.87% | 89.28% |

![OOS detector comparison](source_code/uncertainty_analysis/figures/01_oos_methods.png)

Energy was selected on validation balanced accuracy. Compared with the original MSP, it improved test balanced accuracy by 1.51 percentage points (paired bootstrap 95% interval: +0.71 to +2.27) and OOS F1 by 6.01 points, but decreased OOS recall by 1.40 points. It remains an offline candidate: the deployed router retains MSP to preserve its original operating policy.

The analysis includes 300 stratified validation bootstrap replicates and 1,000 paired stratified test replicates. Test intervals condition on frozen validation selections and do not quantify distribution shift or training uncertainty. The same test benchmark was reused across studies.

[Uncertainty analysis report](source_code/uncertainty_analysis/UNCERTAINTY_RESULTS.md) · [Notebook](source_code/uncertainty_analysis/06_uncertainty_analysis.ipynb)

### 3. V2 single-request comparison and LLM study status

A separate seed-42 subset contains 450 ID examples (three per class) and 100 OOS examples. Its macro-F1 includes all 150 known labels and OOS after rejection, unlike the full-test ID macro-F1 above.

| Local mode | Closed-set ID accuracy | Correct ID acceptance | Macro-F1 (151 labels) | OOS recall | Median classification |
|---|---:|---:|---:|---:|---:|
| Traditional ML | 88.89% | 82.22% | 85.89% | 89% | 0.313 ms |
| DistilBERT | 95.11% | 87.33% | 90.50% | 91% | 9.471 ms |
| Adaptive | 94.67% | 87.56% | 90.30% | 91% | 9.396 ms |

The local benchmark is complete. Earlier Spark API smoke attempts failed; the later V2 application successfully used a different provider/model for individual live tests. A full paid Pure LLM classification benchmark, paired end-to-end benchmark and human response evaluation have **not** been completed. No aggregate LLM accuracy, cost advantage or response-quality score is claimed.

The original comparison protocol and the new service dispatcher are evaluated separately: avoiding generation through a tool or service card is a dispatch-policy effect, not solely a classifier improvement.

[Benchmark protocol and results](source_code/llm_benchmark/LLM_BENCHMARK_RESULTS.md) · [Recorded local metrics](source_code/llm_benchmark/runs/evaluation_results.json)

## Quick Start

The recorded environment is macOS arm64 / Apple M5 / Python 3.14.6. Dependencies are preserved in the project requirements files; matching scikit-learn and joblib versions is particularly important for loading the saved baseline. Other platforms have not been independently verified.

### 1. Install dependencies

```bash
git clone https://github.com/canaus-lumi/IntentBot.git
cd IntentBot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r application/requirements.txt
```

The V2 application is on the default branch.

### 2. Download trained models

The two model bundles are hosted in the [pinned Hugging Face snapshot](https://huggingface.co/canaus821/IntentBot/tree/476a07cb076398331b1dbdfa1706cc2560f5b325). The snapshot is public.

```bash
python -m pip install huggingface_hub
python download_models.py
```

The downloader restores `local_models/baseline/` and `local_models/distilbert/` and refuses to overwrite existing directories. Load only trusted joblib files. The application also requires the retained data, evaluation artifacts and threshold configuration under `source_code/`.

### 3. Configure the optional LLM provider

```bash
cp .env.example .env
```

Edit `.env` on the backend machine using your own provider credentials:

```dotenv
LLM_API_KEY=
LLM_BASE_URL=
LLM_MODEL=
```

Use the provider's supported Chat Completions endpoint and model identifier. The included example originally targets Spark; the latest successful smoke demo used `qwen3.5-flash` with separate provider configuration. Never commit the working `.env` or credentials.

Without a working LLM connection, local tools, service cards and rejection remain available in local modes, and generation failures can fall back to templates. Pure LLM requires valid provider access.

### 4. Run the application

Open two terminals in the repository root, with the virtual environment activated in each.

**Terminal 1 — FastAPI**

```bash
python -m uvicorn application.main:app --host 127.0.0.1 --port 8014
```

**Terminal 2 — Streamlit**

```bash
INTENTBOT_API_URL=http://127.0.0.1:8014 python -m streamlit run application/app.py --server.address 127.0.0.1 --server.port 8514 --theme.base light --theme.primaryColor '#D95787'
```

Open [http://127.0.0.1:8514](http://127.0.0.1:8514). API documentation is available at [http://127.0.0.1:8014/docs](http://127.0.0.1:8014/docs).

If the API cannot load the classifiers, check the model directories, dependency versions and threshold files. Keep both processes running. This is a local teaching application without production authentication; do not expose it directly to the public internet.

### 5. Run regression tests

```bash
python -m unittest discover -s tests -v
```

The supplied V2 regression log records **12 passing tests**, including OOS short-circuiting, adaptive routing, illegal LLM labels, API failure fallback, registry coverage, tool input validation and shopping-list isolation. The tests require the local model artifacts.

## Repository Structure

```text
IntentBot/
├── README.md
├── download_models.py
├── .env.example
├── STAGE1_RESULTS.md ... STAGE4_RESULTS.md
├── application/
│   ├── app.py                  # Streamlit entry point
│   ├── main.py                 # FastAPI entry point
│   ├── inference.py            # Saved classifier inference
│   ├── routing.py              # Adaptive routing
│   ├── service_dispatch.py     # Tool and service dispatch
│   ├── intent_registry.json    # 150-label service registry
│   ├── llm_client.py            # Remote generation
│   ├── chat_ui.py               # Chat interface
│   └── requirements.txt
├── source_code/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_distilbert.ipynb
│   ├── 04_evaluation.ipynb
│   ├── adaptive_routing/
│   ├── uncertainty_analysis/
│   ├── llm_benchmark/
│   ├── data/
│   ├── statistics/
│   └── figures/
├── docs/
│   ├── SERVICE_ROUTING.md
│   └── screenshots/
└── tests/
    ├── test_oos_gate.py
    └── test_service_dispatch.py
```

Model weights are downloaded separately into `local_models/`. Experiment directories retain prediction records, evaluation metrics and figures. Earlier stage reports describe historical versions of the application; this README describes V2.

## Limitations

- The classifiers are trained for English single-label intent recognition, not general conversational understanding, multi-intent planning or verified multi-turn classification. Session history supports reply generation but has not been evaluated as a multi-turn intent benchmark.
- Confidence scores can be wrong even when high. The OOS validation set contains only 100 examples; no independent external OOS test has been conducted. The training run uses a single seed.
- The offline test split is reused across incremental studies. Bootstrap intervals are conditional, and the semantic and energy methods remain exploratory rather than deployed replacements.
- Only three local tools are implemented. Arithmetic, time-zone aliases and single-item shopping operations have limited scope; 107 external service classes are not connected.
- Provider latency and token usage depend on prompts, history, model and network conditions. Full LLM comparisons and human evaluation remain pending.
- The original tokenizer was obtained from a mirror when the official endpoint failed; provenance and hashes are recorded, but the mirror response was not independently matched against the original endpoint.

## References

- Larson et al. (2019). [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/). EMNLP-IJCNLP.
- Devlin et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/). NAACL.
- Sanh et al. (2019). [DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108).
- Zaera et al. (2025). [Efficient Out-of-Scope Detection in Dialogue Systems via Uncertainty-Driven LLM Routing](https://aclanthology.org/2025.acl-industry.25/). Routing inspiration; not a reproduction.
- Arora, Jain and Merugu (2024). [Intent Detection in the Age of LLMs](https://aclanthology.org/2024.emnlp-industry.114/). Semantic-scoring inspiration.

[CLINC150 dataset and license](https://github.com/clinc/oos-eval/blob/master/LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Hosted model artifacts](https://huggingface.co/canaus821/IntentBot)

## Acknowledgements

This project was developed for CUHK IERG4320/IEMS5726A — Data Science in Practice. ChatGPT assisted with project planning, methodological discussion, explanation and documentation; Codex assisted with implementation, debugging and experiment execution. Reported measurements come from saved project records. The final course submission should include the group's verified AI usage declaration.

Third-party assets retain their respective licenses. The project has not selected a separate code license.
