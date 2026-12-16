"""Live application checks. Run directly against a local key-free API."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import requests
from streamlit.testing.v1 import AppTest
from application.client import api_url, chat
from application.inference import accepted, REJECTION


def main():
    url = api_url()
    health = requests.get(url + "/health", timeout=10).json()
    assert health["status"] == "ok" and not health["llm_configured"], health
    assert len(requests.get(url + "/models", timeout=5).json()["models"]) == 2
    for field, value in [("text", x) for x in ("", "  ", "a"*2001, 123, None, "x\x00")] + [
            ("model", "invalid"), ("unexpected", True)]:
        r = requests.post(url + "/chat", json={"text":"Hi",field:value}, timeout=5)
        assert r.status_code == 422, r.text
    for threshold in (.269, .773, .844):
        assert accepted(threshold, threshold) and not accepted(threshold - 1e-9, threshold)
    for model in ("baseline", "distilbert", "adaptive"):
        result, error = chat(url, "Explain quantum entanglement.", model)
        assert not error and result["reply"] == REJECTION and result["api_calls"] == 0
    with patch("application.client.requests.post", side_effect=requests.ConnectionError):
        assert chat(url, "Hello", "adaptive")[0] is None

    ui = AppTest.from_file(str(ROOT / "application/app.py"), default_timeout=45).run()
    assert not ui.exception
    ui.selectbox(key="ib_model").set_value("adaptive").run()
    ui.button(key="ib_example_What is 7 x 7?").click().run()
    state = ui.session_state
    last = state["threads"][state["active"]][-1]["result"]
    assert last["reply"] == "49" and last["mode"] == "adaptive", last
    ui.chat_input[0].set_value("Tell me a joke.").run()
    assert state["threads"][state["active"]][-1]["result"]["response_source"] == "template"
    for page in ("Model Arena", "Intent Explorer", "Model Evaluation", "Chat"):
        ui.button(key="nav_button_" + page).click().run()
        assert not ui.exception, page
        if page == "Model Arena":
            ui.text_input(key="arena_text").set_value("What is 7 x 7?")
            next(b for b in ui.button if b.label == "Compare All Models").click().run()
            assert len(state["ib_comparison"]) == 3
            assert all(r and r["reply"] == "49" for r, _ in state["ib_comparison"])
    next(b for b in ui.button if "New chat" in b.label).click().run()
    assert not state["threads"][state["active"]]
    print("PASS: validation, rejection, quick prompts, fallback, Arena, Explorer, Evaluation and new chat")


if __name__ == "__main__":
    main()
