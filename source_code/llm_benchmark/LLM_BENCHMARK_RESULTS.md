# IntentBot V2 benchmark

The frozen local models were evaluated on the same seed-42 subset, with three requests per ID label and 100 OOS examples. This is a subset of the previously used CLINC150 test split. Macro F1 is calculated over 150 ID labels plus OOS after rejection. Closed-set accuracy uses the 450 ID argmax predictions before rejection. Latency is the median single-request classification time and includes routing for the cascade.

| Mode | Closed-set ID accuracy | ID correct acceptance | Macro F1 | OOS recall | Median classification |
|---|---:|---:|---:|---:|---:|
| Traditional ML | 88.89% | 82.22% | 85.89% | 89% | 0.313 ms |
| DistilBERT | 95.11% | 87.33% | 90.50% | 91% | 9.471 ms |
| Adaptive | 94.67% | 87.56% | 90.30% | 91% | 9.396 ms |

Full metrics and per-sample records are in runs/. The three real Spark smoke attempts yielded two HTTP 403 responses and one connection timeout. There are no successful Spark generations, token totals or verified costs. The before-rejection metric for Pure LLM is unavailable by design. No Pure LLM accuracy, end-to-end advantage, or human rating is reported.

At the current route configuration, a first full run would use 550 classification calls plus 87 chatbot calls, with no automatic benchmark retries. The latter comprises 50 joint calls and 37 adaptive generation calls. Local comparison is available with templates when Spark is unavailable. Joint prompts use one endpoint request per prediction. The interactive client retries a limited set of failures once.

## Run locally

Install the existing application requirements. Copy .env.example to .env and supply a new valid key server-side. The default configuration uses the supplied Spark model identifier and Chat Completions endpoint. The checkout needs the original model bundles under local_models/ or a link to them. Run from the checkout root in two terminals.

```bash
python -m uvicorn application.main:app --host 127.0.0.1 --port 8012
INTENTBOT_API_URL=http://127.0.0.1:8012 python -m streamlit run application/app.py --server.port 8512
```

The benchmark defaults to local-only mode. After verifying provider access and authorizing spend, set a cumulative MAX_API_CALLS and pass --live. An explicit MAX_API_BUDGET blocks runs until pricing is verified. Completed sample/mode pairs, including recorded failures, are skipped on resume. Use a new output directory for an intentional new run. Run a single process per output directory. The append-only attempt journal counts attempts before issuing requests. A process interruption after sending a request and before recording its result can leave an unmatched billed attempt.

```bash
python source_code/llm_benchmark/benchmark.py --experiment classification
python source_code/llm_benchmark/plot_results.py source_code/llm_benchmark/runs
```

Three charts show the available local-only measurements. Paid end-to-end figures require successful paired measurements. The plotting script omits cost plots when costs are unavailable. Human evaluation is an unscored A/B export for completed pairs with two generated replies.
