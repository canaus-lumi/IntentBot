# IntentBot Application

A local, single-turn intent-recognition demonstration. FastAPI loads both preserved models once at startup; Streamlit calls it over HTTP. No generative API, database, external task execution or conversation memory is used.

## Setup and start

Run commands from the **IntentBot project root**. The tested environment is Python 3.14.6 on Apple M5; CPU inference is used for stable deployment. The Scikit-learn version must match the serialized baseline. Use the provided virtual environment, or create one:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r application/requirements.txt
```

Terminal 1:

```bash
.venv/bin/python -m uvicorn application.main:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
.venv/bin/python -m streamlit run application/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false --theme.base light --theme.primaryColor '#15345c'
```

Open http://127.0.0.1:8501. API docs: http://127.0.0.1:8000/docs. Stop each terminal with Ctrl+C. Keep one Uvicorn worker to avoid duplicate model memory. No model downloads happen during startup. Allow startup to finish before sending requests.

The default API URL is http://127.0.0.1:8000; override using `INTENTBOT_API_URL` before launching Streamlit or the sidebar API URL field. Bind to loopback for this local demonstration; this is not an authenticated public service.

## Required model files (not in submission ZIP)

```text
local_models/
  baseline/
    classifier.joblib
    tfidf.joblib
    label2id.json
    id2label.json
  distilbert/
    model.safetensors
    config.json
    tokenizer.json
    tokenizer_config.json
    label2id.json
    id2label.json
source_code/stage3_results/oos_thresholds.json
```

Copy the existing trained Stage 2 bundles into these directories. On another computer, download the **fine-tuned** bundles from a separately supplied project-owner download link, then extract them to the exact structure above. No public download URL has been published or invented. A base DistilBERT download is not a replacement for the 150-class fine-tuned model. Only load trusted joblib bundles. Retain source_code data/statistics/figures/stage2_results/stage3_results for the two explorer pages.

Paths are resolved from the project root using pathlib, not the working directory or a hard-coded username. Fixed thresholds are read directly from the preserved Stage 3 JSON: DistilBERT 0.844, baseline 0.269. Never retune these in the app. OOS is a post-processing decision, not a 151st output class.

## API

- `GET /health`: loaded model names and status; 200 when at least one is ready, 503 if none. `degraded` means one model failed.
- `GET /models`: availability, thresholds and safe load-error descriptions.
- `POST /predict` and `POST /chat`: same stateless inference payload and response.

```bash
curl -X POST http://127.0.0.1:8000/chat -H 'Content-Type: application/json' -d '{"text":"Hello, how are you?","model":"distilbert"}'
```

Model defaults to `distilbert`; `baseline` is the other valid value. Responses contain input_text, model, predicted_intent, top3, confidence, threshold, status, accepted, reply, inference_ms, device and truncated. The predicted_intent remains the best known-class candidate even for a rejected request. Rejection uses confidence < threshold, so equality is accepted.

Input must be a nonblank string of at most 2000 characters without unsupported control characters. Invalid input/model/extra fields return HTTP 422. Missing model/configuration returns 503; unexpected inference failure returns 500 with a safe error message and server log. DistilBERT truncates to 64 tokens including special tokens and reports `truncated`. Baseline uses its saved vectorizer. Neither endpoint reads chat history.

## Timing and limitations

`inference_ms` measures preprocessing and model probability computation after acquiring the inference lock; it excludes queue wait, HTTP transit and response-template formatting. UI `api_roundtrip_ms` includes HTTP and server processing. Stage 2 batch charts are separate: CPU, four threads, 4500 texts, batch 16, median of three runs. These timing values are not interchangeable.

MSP is uncalibrated and high-confidence errors remain. Responses are fixed templates mapped to the actual 150 labels. Unsupported services explicitly say they are not implemented; no transfer, reservation, text, alarm or other operation is performed. No login or user tracking is implemented. History exists only in the Streamlit session and can be cleared.

## Tests and packaging

With both servers running:

```bash
.venv/bin/python application/test_application.py
.venv/bin/python application/package_stage4.py
```

Tests exercise real HTTP inference, validation failures, threshold equality, missing model files in an isolated temporary root, outage handling and Streamlit AppTest flows. Test logs intentionally include missing-model stack traces. The created `IntentBot_stage4_source.zip` excludes local_models, environments, compiled caches and all weight formats. Existing Stage 1–3 results and the previous submission ZIP are not changed.

For a short demo: greet; switch model; try an unknown request; show the high-confidence timezone/time error; open Dataset Explorer; open Model Evaluation and explain batch timing and OOS limitations.

Implementation references: https://fastapi.tiangolo.com/advanced/events/ and https://docs.streamlit.io/develop/api-reference/chat/st.chat_input.
