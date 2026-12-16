# Stage 4 Results — IntentBot Application Development

## System Architecture

Browser → Streamlit (`application/app.py`) → HTTP `/chat` → FastAPI (`application/main.py`) → cached ModelStore (`application/inference.py`) → saved classifier → per-model MSP threshold → fixed response template.

The Dataset Explorer and Model Evaluation pages read saved CSV/JSON/PNG artifacts directly. They do not retrain, recompute thresholds or call a generative service. ModelStore loads both models once during FastAPI lifespan startup. Requests select the cached model, use CPU with four Torch threads, and serialize inference for predictable resource use. DistilBERT uses eval() and inference_mode(), its saved tokenizer, and max_length=64. Baseline uses the preserved TF-IDF/vectorizer and classifier. Mapping consistency is checked at startup.

## Implemented Functionality

- GET /health, GET /models, POST /predict and POST /chat.
- Default DistilBERT; model selection supports baseline without reloading weights.
- Original thresholds: 0.844 / 0.269. Reject below threshold; accept equality. OOS remains post-processing.
- Input text, model, predicted candidate, Top 3 probabilities, confidence, threshold, status, reply and inference milliseconds returned.
- 150 response mappings generated from real labels; common English templates and explicit unimplemented-service replies. No external action is claimed.
- Three Streamlit pages; chat history, example requests, clear history, model panel, actual dataset samples and saved experimental plots.
- Empty/whitespace/type/control-character/unknown-model/oversized input validation; missing model and API outage handling.
- No model training, new models, threshold selection, generative API, database or multi-turn understanding.

## Startup

See `application/README.md` for full commands and model directory setup. From project root, run these in separate terminals:

```bash
.venv/bin/python -m uvicorn application.main:app --host 127.0.0.1 --port 8000
.venv/bin/python -m streamlit run application/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false --theme.base light --theme.primaryColor '#15345c'
```

UI: http://127.0.0.1:8501. API documentation: http://127.0.0.1:8000/docs. Services were actually started on these addresses and used for HTTP tests and browser inspection. The browser showed a real greeting response, Top 3, confidence/threshold and timings; Dataset Explorer and Model Evaluation navigation was inspected. Narrow-screen layout stacks the chat and inference panel vertically.

## Real Test Results

Automated checks passed: 25 HTTP/negative cases and 6 Streamlit UI flows. Raw responses: `application/test_results/api_test_results.json`; UI flows: `application/test_results/ui_test_results.json`. No test substitutes a fabricated model prediction.

| Case | Model | Prediction | Confidence | Status | Inference ms |
|---|---|---|---:|---|---:|
| known | distilbert | greeting | 0.972469 | Accepted | 816.101 |
| paraphrase | distilbert | greeting | 0.967687 | Accepted | 19.356 |
| low_confidence | distilbert | calculator | 0.402921 | Rejected | 17.907 |
| unknown | distilbert | definition | 0.487645 | Rejected | 20.389 |
| high_confidence_error | distilbert | time | 0.980549 | Accepted | 20.372 |
| oos_false_accept | distilbert | weather | 0.978423 | Accepted | 19.242 |
| long_valid | distilbert | greeting | 0.912881 | Accepted | 18.717 |
| known | baseline | greeting | 0.949570 | Accepted | 8.476 |
| paraphrase | baseline | greeting | 0.646162 | Accepted | 0.576 |
| low_confidence | baseline | maybe | 0.019956 | Rejected | 0.403 |
| unknown | baseline | maybe | 0.019211 | Rejected | 0.491 |
| high_confidence_error | baseline | time | 0.961588 | Accepted | 0.540 |
| oos_false_accept | baseline | weather | 0.964535 | Accepted | 0.521 |
| long_valid | baseline | greeting | 0.813970 | Accepted | 0.475 |
| default_model | distilbert | greeting | 0.969916 | Accepted | 16.888 |

Known request: “Hello, how are you?”; paraphrase: “Hi there”. Both models accepted greeting. “zxqv blorp 9283” and “Explain quantum entanglement” were rejected by both models. These are selected demonstration inputs, not a new evaluation dataset or claimed aggregate accuracy.

The preserved high-confidence error “what time is it in phoenix” was accepted as time by both models, while the official test label is timezone. “give me the weather forecast for today” was also accepted by both although its OOS test label is oos. No routing rule hides or corrects these failures.

A 1500-character repeated greeting runs successfully; DistilBERT reports truncation. A 2001-character input returns 422. Empty text, whitespace, numeric/null input, NUL characters, unsupported model and unexpected fields return 422. Threshold equality is directly tested. A real connection to a closed local port exercises API-unavailable messaging, and an isolated root without weights exercises loader failures without moving production files.

Streamlit AppTest used the running FastAPI to verify DistilBERT chat, baseline switching, clearing history, API outage display, and both artifact pages. Health checks reached both actual servers. Missing-model traceback messages in tests.log are expected test evidence, not failures of the running production instance.

## Timing and Existing Experimental Results

Live single-request inference timing is distinct from API round-trip latency and from Stage 2 batch timing. CPU startup/cold requests and host load can affect timing; the test rows are actual observations, not a new controlled benchmark. Existing official test accuracy / macro F1 remain baseline 90.62% / 90.56%, DistilBERT 95.24% / 95.23%.

## Models and Delivery

Existing bundles remain in `local_models/distilbert/` and `local_models/baseline/`. Configuration is read directly from `source_code/stage3_results/oos_thresholds.json`. Nothing in these files is modified. Models must be supplied separately when moving to another machine; no download link has been published. The README explains exact files and placement; the model serialization version is pinned in requirements.txt and the complete tested environment in requirements-lock.txt.

`application/package_stage4.py` creates `IntentBot_stage4_source.zip`, excluding local_models, all model weight formats, environments, caches and log files. The previous ZIP is preserved. The ZIP contains experiment artifacts needed by explorer pages and JSON test evidence. It cannot infer without separately installed trained bundles.

## Limitations and Remaining Work

This is a local demonstration, not a production deployment. No authentication, public hosting, real transactions or persistent conversation store is implemented. English CLINC-style requests only; MSP is uncalibrated and may accept unknown requests or reject known ones. Inputs beyond 64 tokens are truncated for DistilBERT with an explicit UI warning. CPU requests are serialized. The API does not fall back silently if the selected model is unavailable. A partial model load reports degraded health and leaves the working model usable.

All requested application development and real tests are complete. A shareable weight download link and hosting are not created; they can be supplied later if required. No extra Agent features were added.

## Preservation Check

SHA-256 checks confirmed 155 prior experiment/model files unchanged. The previous application/README.md was only a placeholder and was replaced with the requested application guide.

## File Inventory

- `application/README.md`
- `application/app.py`
- `application/client.py`
- `application/inference.py`
- `application/main.py`
- `application/package_stage4.py`
- `application/requirements-lock.txt`
- `application/requirements.txt`
- `application/responses.json`
- `application/test_application.py`
- `application/test_results/api.log`
- `application/test_results/api_test_results.json`
- `application/test_results/integrity.json`
- `application/test_results/prior_hashes.json`
- `application/test_results/streamlit.log`
- `application/test_results/tests.log`
- `application/test_results/ui_test_results.json`
- `STAGE4_RESULTS.md`
- `IntentBot_stage4_source.zip` (no model weights)
