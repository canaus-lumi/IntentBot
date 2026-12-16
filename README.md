<div align="center">

# IntentBot

**Reliable and Efficient Intent Recognition for Intelligent Service Routing**

CUHK · IERG4320 / IEMS5726A · Data Science in Practice

![Python](https://img.shields.io/badge/Python-3.14.6-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-DistilBERT-EE4C2C) ![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688) ![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)

[Overview](#overview) · [Demo](#application-demo) · [Experiments](#experimental-results) · [Quick Start](#quick-start) · [References](#references)

</div>

**[Open the live browser demo](https://pennyqin-intentbot.static.hf.space/)** · [Hugging Face Space](https://huggingface.co/spaces/PennyQIN/IntentBot) · [Download source ZIP](https://github.com/canaus-lumi/IntentBot/archive/refs/heads/main.zip) · [Demo walkthrough](application/README.md) · [Docker deployment](#docker-and-hugging-face-spaces) · [Trained models](https://huggingface.co/canaus821/IntentBot)

## Online demo

Open the [public demo](https://pennyqin-intentbot.static.hf.space/) in a modern browser. No installation, login or API key is needed. In Adaptive Routing, try **What is 7 x 7?** for a direct prediction, **Book a flight to Tokyo.** for the second stage and **Explain quantum entanglement.** for rejection. No external booking is performed.

The static Space downloads trained model assets on demand (about 20 MB for TF-IDF + LR and 68 MB for DistilBERT). Inference runs in a browser worker. Messages stay in the tab. A new chat resets the shopping list. The browser edition includes the five prompt groups, local tools, service notices, templates and prediction inspector. For provider access, Model Arena, Intent Explorer and the evaluation dashboard, use the full app below.

The browser export uses float32 LR coefficients, row-wise INT8 DistilBERT matrices, approximate GELU and a simplified English WordPiece tokenizer. Across 17 quick prompts × three modes, the browser engine and Python API agreed on all 51 top labels, accept/reject decisions and route lengths. The largest top-confidence difference was 1.38 percentage points. This is a small compatibility check. All benchmark tables below refer to the original Python implementation.

## Try IntentBot on Windows

1. Download the ZIP from **Code → Download ZIP** and extract it to a short, writable path such as `D:\Demo`. Allow at least 5 GB of free space.
2. Double-click **Start_IntentBot.bat** in the extracted folder. Keep the window open. The browser opens once both models and the web app are ready.
3. In **Chat**, choose **Adaptive Routing** and try **What is 7 x 7?** (expected answer **49**). Then try **Add milk to my shopping list.** followed by **What is on my shopping list?**

Windows 10/11 x64 with PowerShell is required for this shortcut. First launch needs internet access to PyPI, GitHub (if Python 3.14 is missing) and [Hugging Face](https://huggingface.co/canaus821/IntentBot/tree/476a07cb076398331b1dbdfa1706cc2560f5b325). Allow several minutes. The launcher checks the installer and model hashes, stores its environment under `.intentbot` and saves weights under `local_models`. No training, Git, administrator access or API key is required. If a download fails, check connectivity and run the launcher again.

**Local mode** means remote generation is optional. Open **LLM settings** in the left column to test and connect a provider. Local classification, rejection, tools and service cards still work. Pure LLM needs separate credentials. Press **Ctrl+C** in the launcher to stop. Double-click the same file to restart. If the browser does not open, use the URL printed in the window. For manual setup see [Quick Start](#quick-start).

## Overview

IntentBot is an English task-oriented assistant that identifies user intent, rejects uncertain requests and routes accepted requests to an appropriate response or service. Rather than sending every request to a large language model (LLM), it uses locally trained classifiers to determine whether and how a request should be handled.

The project investigates three related questions: how accurately lightweight classifiers recognize intent, how reliably they reject out-of-scope (OOS) requests, and how adaptive computation can reduce classification overhead. A service-aware application demonstrates these methods through natural-language responses, working local tools and explicit external-service routing cards.

| 150 | 95.24% | 35.55% |
| :---: | :---: | :---: |
| Known intent classes | DistilBERT closed-set test accuracy | Adaptive routing batch CPU time reduction |

The accuracy and timing figures refer to the offline experiments described below, not to end-to-end LLM response performance.

![Earlier V2 chat interface](docs/screenshots/01-chat.png)

## Application Demo

**Chat → Quick prompts** has 17 examples in five groups. Pick **Local tools** for calculation or time zones, **Shopping list** for a multi-step task, **Service cards** for unconnected integrations, **Language** for generation or template fallback, and **Rejection** for the limits of the classifier. The inspector shows the route, confidence, latency and actual API calls.

**Model Arena** compares Traditional ML, Deep Learning and Adaptive Routing without a key. After a provider is connected, Pure LLM replaces Traditional ML. Connecting is optional. Follow the [provider and privacy guide](application/README.md#llm-settings) before sending requests. The repository screenshots show the earlier V2 layout; the current release adds session settings and grouped prompts.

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

Use the [Windows shortcut](#try-intentbot-on-windows) or run the commands below from the extracted root on macOS/Linux. Python 3.14 is the tested series. No training or provider credentials are needed for local evaluation.

~~~sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r application/requirements.txt
python launch_intentbot.py
~~~

The launcher checks the [pinned model snapshot](https://huggingface.co/canaus821/IntentBot/tree/476a07cb076398331b1dbdfa1706cc2560f5b325) against the SHA-256 manifest, fetches missing files and starts both services. FastAPI and Streamlit default to 8000 and 8501 on loopback. Busy ports are replaced automatically. Use the printed URL. Leave the console open.

### Optional language generation

**LLM settings → Provider → Model ID → API key → Test & connect** makes one short, potentially billable request. Supported presets include DeepSeek, OpenAI and Qwen (Beijing or Singapore workspace). Use a limited key on a trusted host only. The server handles credentials in session memory. A connected provider may receive the current request and recent accepted conversation turns. **Disconnect and clear key** removes the session override. For a private backend and other compatible providers, see [configuration and troubleshooting](application/README.md#llm-settings). Never paste credentials into chat or commit a working .env file.

### Rebuilding the public static Space

From the installed Python environment, run `python web/export.py /path/to/empty-output` with a separate empty destination outside the checkout. This fetches the verified source models if missing and writes the browser code, metadata and derived weights. Upload just that directory to a **static** Space with the supplied card. Never commit the generated weights or include them in the course ZIP. The [browser source](web/) is separate from the full application.

### Docker and Hugging Face Spaces

The current public demo uses the static export above. The optional Docker deployment below runs the full Python application and requires a hosting plan that supports Docker. The account used for the public demo was prompted to upgrade to PRO for Docker CPU hosting.

The Docker image installs CPU PyTorch, downloads and verifies the published model bundles at build time, and launches one private FastAPI process plus Streamlit on port 7860. Runtime startup loads the classifiers from disk. Only the web UI is exposed. A free Space can sleep and take time to wake. Chat history is session-local. Shopping rows are stored in temporary server SQLite storage and may disappear after a restart. Use fictional examples.

~~~sh
docker build -t intentbot .
docker run --rm -p 127.0.0.1:7860:7860 intentbot
~~~

To deploy a public copy, sign in to a Hugging Face account with Space creation rights. The publisher selects runtime files, writes the Space metadata and references the pinned weights. It excludes credentials and local model files. Review the list in publish_space.py before publishing.

~~~sh
python -m pip install huggingface_hub
hf auth login
python publish_space.py --name IntentBot
~~~

For a subsequent release under the same account use the same command with --update. Check the Space build log and test Chat after startup. Shared provider credentials are disabled in hosted mode. Do not expose the FastAPI port. See [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker).

### Reproduce the checks

Run these in the installed Python environment. On Windows use .intentbot\env\Scripts\python.exe instead of python. The first command runs a temporary instance. The final command needs a running key-free backend, with INTENTBOT_API_URL set if the port differs from 8000.

~~~sh
python launch_intentbot.py --check
python -m unittest discover -s tests -v
python application/test_application.py
~~~

The release suite covers the real local classifiers, all 17 prompts, fallback, routing, SQLite isolation and mocked provider calls. A passing mock does not measure an external model's accuracy, availability or fees. Stage reports and archived test outputs refer to earlier runs.

### Course archive

From a clean Git checkout run **python application/package_stage4.py** to produce **IntentBot-Submission.zip**. The archive includes the pipeline in source_code and the deployable app and model link in application, plus launch scripts, documentation and tests. Submit the report and demonstration video separately. No model weights, real keys or local environments belong in the ZIP.

## Repository Structure

```text
IntentBot/
├── README.md
├── Start_IntentBot.bat
├── launch_intentbot.py
├── Dockerfile
├── publish_space.py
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

Model weights are downloaded separately into `local_models/`. Experiment directories retain prediction records, evaluation metrics and figures. Earlier stage reports describe historical versions of the application; this guide describes the current release.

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
