"""HTTP transport between Streamlit and IntentBot."""
import json
import os
import requests


def chat(base_url, text, model, history=(), on_chunk=None, session_id=None):
    payload = {"text":text, "model":model, "history":list(history)}
    if session_id:
        payload["session_id"] = session_id
    path = "/chat/stream" if on_chunk else "/chat"
    try:
        with requests.post(base_url.rstrip("/")+path, json=payload, timeout=(3,100),
                           stream=bool(on_chunk)) as response:
            if not response.ok:
                return None, f"IntentBot API returned HTTP {response.status_code}."
            if not on_chunk:
                return response.json(),None
            for line in response.iter_lines(chunk_size=128):
                if not line:
                    continue
                event=json.loads(line)
                if "delta" in event:
                    on_chunk(event["delta"])
                elif "result" in event:
                    return event["result"],None
                elif "error" in event:
                    return None,event["error"]
    except (requests.RequestException,ValueError):
        return None,"Backend connection failed. Try again when it is available."
    return None,"The reply stream ended unexpectedly."


def api_url():
    return os.getenv("INTENTBOT_API_URL","http://127.0.0.1:8000")


def status():
    try:
        return requests.get(api_url()+"/health",timeout=2).json()["llm_status"]
    except (requests.RequestException,ValueError,KeyError):
        return "Backend unavailable"
