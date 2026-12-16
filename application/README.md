# IntentBot | Running the application

**Windows 10/11 x64** · Extract the complete archive to a writable folder. Double-click
`Start_IntentBot.bat` inside application. Keep the console open. Allow at least 5 GB of
free space and an internet connection on first launch. Use Ctrl+C to stop.
The console prints the actual URL if port 8501 was already occupied.

**macOS or Linux** · From the root, create a Python 3.14 environment and run:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r application/requirements.txt
python application/launch_intentbot.py
```

The launcher retrieves [both trained model bundles](https://huggingface.co/canaus821/IntentBot/tree/476a07cb076398331b1dbdfa1706cc2560f5b325) and verifies the ten files against
`application/model_sha256.json`. Keep `source_code` beside `application`. A missing file is
downloaded again. An unexpected hash stops startup without replacing existing weights.
Move the mismatched file aside and retry. Do not load untrusted joblib files.

## Five-minute demo

1. **Chat → Adaptive Routing → Quick prompts → Local tools**. Ask "What is 7 x 7?".
   Expect 49 and a direct baseline path in the inspector.
2. Under **Shopping list**, add milk and eggs, read the list, remove milk, then read again.
   Each new chat has its own list. Use fictional items. The server stores list rows in SQLite.
3. **Service cards** → book a flight to Tokyo. The second stage classifies it, but no flight is booked.
4. **Rejection** → quantum entanglement. Inspect the rejected candidate and zero calls.
   The meeting reminder illustrates a false rejection. These examples are demonstrations, not a new evaluation set.
5. Open **Intent Explorer** and compare a labeled sample in **Model Arena**. Without a provider,
   Arena compares LR, DistilBERT and Adaptive. With one, Pure LLM replaces standalone LR.
   **Model Evaluation** displays recorded offline results.

## LLM settings

In Chat, Pure LLM answers general questions in the user’s language. Labels are informational. No services run. Arena and classification benchmarks retain the 150-intent rejection rule.

Local tools, service cards and rejection work without a key. Language intents get a marked template
when generation is unavailable. To enable **Pure LLM** and generated answers:

1. Use **LLM settings** in the left column. Choose [DeepSeek](https://api-docs.deepseek.com/),
   [OpenAI](https://platform.openai.com/api-keys) or [Qwen](https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope).
   Create a restricted, low-budget API key. For Qwen, select the key's region and use the default
   `qwen-plus` on the [regional trial endpoint](https://help.aliyun.com/zh/model-studio/regions/).
   **Advanced settings** lets you change the model or supply a dedicated workspace ID.
   For other providers, enter a non-reasoning model ID with streaming and JSON support.
2. Check the destination and paste the key into **API key**. **Test & connect** sends one short,
   potentially billable Chat Completions request. Success confirms basic text access only.
3. Start a fresh chat. Try **Language → Tell me a joke.** Check the response badge, calls and tokens.
   Pure LLM requires JSON label output. Local modes use streaming for generated replies.
   Arena can send up to three calls per comparison. Invalid output never triggers a tool in Pure LLM.
4. **LLM settings → Disconnect and clear key** removes the session override. Local server defaults,
   if configured, resume. Prior messages remain visible. Refreshing the page resets the session.

Only use a trusted HTTPS deployment or localhost. The key passes through the Streamlit server and
private FastAPI process, and is forwarded to the selected provider. It is held in session memory.
The app does not save it to disk or include it in chat history. Prompts and up to four accepted
turn pairs can be sent to the provider. Do not enter sensitive information or paste keys into chat.

**Custom local provider** · Copy `application/.env.example` to `.env` in the project root. Set all three fields
using the same provider, including the HTTPS base URL (up to /v1 if applicable) and exact model ID.
Restart the backend. Never commit that file.
HTTP 401/403 usually means key or region issues, 400/404 model or format issues, and 429 quota limits.
If a provider cannot stream or return valid JSON, select a compatible model.

## Verification

Run `python application/launch_intentbot.py --check` in the installed environment for a temporary local health and
calculator test. Run `python -m unittest discover -s application/tests -v` for the offline test suite.
Keep the backend on loopback. Run both services locally. See the [project guide](PROJECT.md) for evaluation and setup.
