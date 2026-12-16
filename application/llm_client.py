"""Server-side Chat Completions client with metering and bounded retries."""
import json
import os
from pathlib import Path
from time import perf_counter, sleep
from urllib.parse import urlsplit

import requests


def load_local_env():
    if os.getenv("INTENTBOT_HOSTED") == "1":
        return
    path = Path(__file__).resolve().parents[1] / ".env"
    if path.is_file():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() in {"LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"}:
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LLMClient:
    def __init__(self, reserve=None, retries=0):
        load_local_env()
        self.key = os.getenv("LLM_API_KEY")
        self.model = os.getenv("LLM_MODEL") or "Unconfigured"
        url = os.getenv("LLM_BASE_URL", "").rstrip("/")
        if not url or self.model == "Unconfigured" or urlsplit(url).scheme != "https":
            self.key = None
            url = "https://unconfigured.invalid"
        self.url = url if url.endswith("/chat/completions") else url + "/chat/completions"
        self.last_status = "Configured · awaiting request" if self.key else "Local only"
        self.reserve = reserve
        self.retries = retries

    def complete(self, messages, validate, limit, on_chunk=None):
        started = perf_counter()
        stats = dict(api_calls=0, api_failures=0, input_tokens=None, output_tokens=None,
                     total_tokens=None, cached_tokens=None, reasoning_tokens=None,
                     api_cost=None, llm_model=None, llm_ms=None, llm_first_token_ms=None, usage_complete=False)
        value = None
        error = "Open LLM settings to connect a provider." if not self.key else None
        metered_calls = 0
        for i in range(self.retries+1 if self.key else 0):
            if self.reserve is not None and not self.reserve():
                error = "API budget or call limit reached."
                break
            stats["api_calls"] += 1
            retry = False
            try:
                payload = {"model": self.model, "messages": messages, "temperature": 0.1,
                           "max_tokens": limit, "stream": on_chunk is not None}
                host = urlsplit(self.url).hostname or ""
                if host == "api.deepseek.com":
                    payload["thinking"] = {"type": "disabled"}
                elif host.endswith(".maas.aliyuncs.com") and self.model.lower().startswith("qwen3"):
                    payload["enable_thinking"] = False
                if on_chunk is not None:
                    payload["stream_options"] = {"include_usage": True}
                request_started = perf_counter()

                def emit(delta):
                    if stats["llm_first_token_ms"] is None:
                        stats["llm_first_token_ms"] = (perf_counter() - request_started) * 1000
                    if on_chunk is not None:
                        on_chunk(delta)

                with requests.post(self.url, headers={"Authorization": f"Bearer {self.key}"},
                                   json=payload, stream=on_chunk is not None,
                                   timeout=(5,45), allow_redirects=False) as response:
                    if response.status_code != 200:
                        error = f"LLM request failed (HTTP {response.status_code})."
                        retry = response.status_code == 429
                        data = None
                    elif "text/event-stream" in response.headers.get("Content-Type", ""):
                        data = self.read_stream(response, emit)
                    else:
                        data = response.json()
                if data is not None:
                    usage = data.get("usage") or {}
                    stats["llm_model"] = data.get("model")
                    if all(isinstance(usage.get(k), int) for k in ("prompt_tokens","completion_tokens","total_tokens")):
                        metered_calls += 1
                    for dest, amount in (
                        ("input_tokens", usage.get("prompt_tokens")),
                        ("output_tokens", usage.get("completion_tokens")),
                        ("total_tokens", usage.get("total_tokens")),
                        ("cached_tokens", (usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
                        ("reasoning_tokens", (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")),
                    ):
                        if isinstance(amount, int) and amount >= 0:
                            stats[dest] = (stats[dest] or 0) + amount
                    value = validate(data["choices"][0]["message"]["content"])
                    error = None
                    break
            except requests.RequestException:
                error = "LLM connection failed or timed out."
                retry = False
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                error = "LLM returned an invalid response."
                retry = False
            stats["api_failures"] += 1
            if not retry:
                break
            if i < self.retries:
                sleep(min(2**i, 3))
        if stats["api_calls"]:
            stats["llm_ms"] = (perf_counter()-started)*1000
            stats["usage_complete"] = metered_calls == stats["api_calls"]
        if stats["api_calls"]:
            self.last_status = "Online" if not error else error
        return value, stats, error

    @staticmethod
    def read_stream(response, on_chunk):
        parts, usage, model, complete = [], {}, None, False
        response.encoding = "utf-8"
        for line in response.iter_lines(decode_unicode=True, chunk_size=128):
            if not line.startswith("data:"):
                continue
            line = line[5:].strip()
            if line == "[DONE]":
                complete = True
                break
            item = json.loads(line)
            if item.get("error"):
                raise ValueError("Provider stream error")
            usage = item.get("usage") or usage
            model = item.get("model") or model
            for choice in item.get("choices", []):
                delta = choice.get("delta", {}).get("content")
                if isinstance(delta, str) and delta:
                    parts.append(delta)
                    if on_chunk:
                        on_chunk(delta)
                complete = complete or bool(choice.get("finish_reason"))
        if not parts or not complete:
            raise ValueError("Incomplete stream")
        return {"usage":usage, "model":model,
                "choices":[{"message":{"content":"".join(parts)}}]}


def structured(content, labels, *, with_reply):
    text = content.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1][:-3].strip()
    obj = json.loads(text)
    if not isinstance(obj, dict) or obj.get("intent") not in labels:
        raise ValueError("Unrecognized intent")
    if with_reply and (not isinstance(obj.get("reply"), str) or not obj["reply"].strip()):
        raise ValueError("Missing reply")
    return obj
