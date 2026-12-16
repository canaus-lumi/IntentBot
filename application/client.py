"""HTTP transport between Streamlit and IntentBot."""
import json
import os
import requests


def chat(base_url, text, model, history=(), on_chunk=None, session_id=None, provider_headers=None, *, free_chat=False):
    payload = {"text":text, "model":model, "history":list(history)}
    if free_chat:
        payload["free_chat"] = True
    if session_id:
        payload["session_id"] = session_id
    path = "/chat/stream" if on_chunk else "/chat"
    try:
        with requests.post(base_url.rstrip("/")+path, json=payload, timeout=(3,100),
                           stream=bool(on_chunk), headers=provider_headers, allow_redirects=False) as response:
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
        return requests.get(api_url()+"/health",timeout=2).json()
    except (requests.RequestException,ValueError,KeyError):
        return {}


def check_connection(config):
    try:
        response = requests.post(api_url()+"/llm/check", headers=config, timeout=(5, 55), allow_redirects=False)
        if response.status_code == 200:
            return response.json()["error"]
    except (requests.RequestException, ValueError, KeyError):
        pass
    return "Cannot reach the connection test. Check the backend and retry."
