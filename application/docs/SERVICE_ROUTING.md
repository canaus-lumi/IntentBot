# IntentBot V2 service routing

```mermaid
flowchart LR
  UI["Chat / Arena"] --> API["FastAPI chat or stream"]
  API --> DL["Deep Learning / Adaptive"]
  API --> PURE["Pure LLM · one joint request"]
  DL --> GATE{"Accepted by original OOS gate?"}
  PURE --> VALID{"Valid known intent?"}
  GATE -- No --> REJECT["Local rejection · zero provider calls"]
  VALID -- OOS --> DISCARD["Discard generated text · local rejection"]
  VALID -- "Invalid output" --> ERROR["Validation error · no execution"]
  GATE -- Yes --> DISPATCH["Service Dispatcher · 150-label registry"]
  VALID -- Yes --> DISPATCH
  DISPATCH -- LLM --> REPLY["Generate once for local modes / reuse joint reply"]
  DISPATCH -- Tool --> TOOL["Calculator / time / scoped SQLite list"]
  DISPATCH -- External --> CARD["Not Connected service card"]
```

The registry assigns 39 intents to language generation, 4 labels to three local tools, and 107 to service cards. Definitions and parameters are application metadata. The examples are copied from the original CLINC150 training split. No validation or test utterances were used to build the registry.

Arena allocates a separate fresh shopping-list namespace for each model on each comparison. Chat shopping lists are stored in SQLite under an opaque conversation UUID. A new chat begins with an empty list. In the browser, conversation IDs are session-local and are not restored after a new session. Treat this as a local application, without multi-user authentication. Set `INTENTBOT_SHOPPING_DB` to choose a different SQLite file.

The previous offline benchmarks call the original response policy. Live API requests use the service dispatcher. Any provider savings from routing to tools or service cards are a dispatch effect, independent of the classifier comparison. Pure LLM still consumes one provider request before the dispatcher can act.

The calculator handles basic arithmetic only. Time lookup accepts IANA names and a small set of named aliases, with Asia/Hong_Kong as the displayed default. Unknown locations require clarification. Shopping mutations accept one explicit item and action. External services report their connection status and typical required inputs.
