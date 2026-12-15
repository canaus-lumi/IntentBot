"""Server-side Chat Completions client with metering and bounded retries."""
import json
import os
from pathlib import Path
from time import perf_counter, sleep
from urllib.parse import urlsplit

import requests


def load_local_env():
    path = Path(__file__).resolve().parents[1] / ".env"
    if path.is_file():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() in {"LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"}:
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LLMClient:
    def __init__(self, reserve=None, retries=1):
        load_local_env()
        self.key = os.getenv("LLM_API_KEY")
        self.model = os.getenv("LLM_MODEL", "spark-x2.6")
        url = os.getenv("LLM_BASE_URL", "https://maas-api.cn-huabei-1.xf-yun.com/v2").rstrip("/")
        self.url = url if url.endswith("/chat/completions") else url + "/chat/completions"
        if urlsplit(self.url).scheme != "https":
            raise ValueError("LLM endpoint must use HTTPS")
        self.reserve = reserve
        self.retries = retries

    def complete(self, messages, validate, limit):
        started = perf_counter()
        stats = dict(api_calls=0, api_failures=0, input_tokens=None, output_tokens=None,
                     total_tokens=None, cached_tokens=None, reasoning_tokens=None,
                     api_cost=None, llm_model=None, llm_ms=None, usage_complete=False)
        value = None
        error = "LLM is not configured." if not self.key else None
        metered_calls = 0
        for i in range(self.retries+1 if self.key else 0):
            if self.reserve is not None and not self.reserve():
                error = "API budget or call limit reached."
                break
            stats["api_calls"] += 1
            retry = False
            try:
                response = requests.post(self.url, headers={"Authorization": f"Bearer {self.key}"},
                                         json={"model": self.model, "messages": messages,
                                               "temperature": 0.1, "max_tokens": limit, "stream": False},
                                         timeout=(5,45), allow_redirects=False)
                if response.status_code != 200:
                    error = f"LLM request failed (HTTP {response.status_code})."
                    retry = response.status_code == 429 or response.status_code >= 500
                else:
                    data = response.json()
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
                retry = True
            except (ValueError, KeyError, IndexError, TypeError):
                error = "LLM returned an invalid response."
                retry = True
            stats["api_failures"] += 1
            if not retry:
                break
            if i < self.retries:
                sleep(min(2**i, 3))
        if stats["api_calls"]:
            stats["llm_ms"] = (perf_counter()-started)*1000
            stats["usage_complete"] = metered_calls == stats["api_calls"]
        return value, stats, error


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
