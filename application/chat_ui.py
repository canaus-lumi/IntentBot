"""Chat presentation and session handling for the Streamlit frontend."""
import base64
from html import escape
import json
import os
from pathlib import Path

import streamlit as st

from application.client import chat

ASSETS = Path(__file__).with_name("chat_assets")
# CLINC150 official domain taxonomy: github.com/clinc/oos-eval/blob/master/data/domains.json
DOMAIN = {
    label: domain for domain, labels in json.loads((ASSETS / "domains.json").read_text()).items()
    for label in labels
}
MODELS = {"distilbert": "DistilBERT", "baseline": "TF-IDF + Logistic Regression"}
EXAMPLES = ("Add milk to my shopping list.", "What is the weather in London?",
            "Remind me about my meeting at 3 pm.", "Explain quantum entanglement.")


def icon(name, css_class):
    data = base64.b64encode((ASSETS / f"{name}.svg").read_bytes()).decode()
    return f'<img class="{css_class}" src="data:image/svg+xml;base64,{data}" alt="">'


def brand():
    st.html(f'<div class="ib-brand">{icon("logo", "ib-logo")}<div>'
            '<h1>IntentBot</h1><p>Reliable &amp; Efficient Intent Understanding</p></div></div>')


def markup(message):
    user = message["role"] == "user"
    result = message.get("result")
    author = "You" if user else "IntentBot"
    avatar = icon("user" if user else "bot", "ib-avatar")
    content = f'<div class="ib-copy">{escape(str(message["content"]))}</div>'
    if result:
        label = result["predicted_intent"]
        rejected = not result["accepted"]
        domain = "rejected" if rejected else DOMAIN.get(label, "neutral")
        theme = escape(domain.replace(" ", "-"), quote=True)
        status = "Rejected · OOS" if rejected else "Accepted"
        model = escape(MODELS.get(result["model"], result["model"]))
        content += (
            f'<div class="ib-meta {theme}"><span class="ib-pill">{escape(label)}</span>'
            f'<span>Confidence {result["confidence"]:.2%}</span>'
            f'<span>{model}</span><span>{result["inference_ms"]:.1f} ms</span>'
            + ('<strong>Rejected · OOS</strong>' if rejected else '') + '</div>'
            f'<details class="ib-details {theme}"><summary>Prediction Details</summary>'
            f'<p class="ib-decision"><strong>{status}</strong> · Threshold {result["threshold"]:.3f}</p>'
            '<p class="ib-top-label">Top 3 predicted intents</p>'
        )
        for candidate in result["top3"]:
            p = min(1.0, max(0.0, float(candidate["probability"])))
            content += (f'<div class="ib-prob"><span>{escape(candidate["intent"])}</span><span>{p:.2%}</span>'
                        f'<progress max="1" value="{p}" aria-label="{escape(candidate["intent"], quote=True)}"></progress></div>')
        if result.get("truncated"):
            content += '<p>Input truncated to 64 tokens.</p>'
        content += '</details>'
    side = "user" if user else "bot"
    return (f'<article class="ib-turn ib-{side}" aria-label="{author}">{avatar}'
            f'<div class="ib-bubble">{content}</div></article>')


def render_chat():
    history = st.session_state.setdefault("messages", [])
    with st.container(key="ib_chat", gap=None):
        with st.container(key="ib_toolbar", horizontal=True, vertical_alignment="center"):
            model = st.selectbox("Model", list(MODELS), format_func=MODELS.__getitem__,
                                 key="ib_model", width=238, label_visibility="collapsed")
            with st.popover("Examples"):
                for i, example in enumerate(EXAMPLES):
                    if st.button(example, key=f"ib_example_{i}"):
                        st.session_state.ib_pending = example
            if st.button("Clear chat", key="ib_clear"):
                history.clear()
                st.session_state.pop("ib_pending", None)
                st.rerun()
        transcript = st.container(key="ib_transcript", height=600, border=False, gap=None, autoscroll=True)
        with st.container(key="ib_composer"):
            typed = st.chat_input("Type a message...", max_chars=2000, key="ib_message")
        pending = st.session_state.pop("ib_pending", None)
        text = (typed or pending or "").strip()
        with transcript:
            if not history and not text:
                st.html('<div class="ib-empty"><strong>How can I help?</strong>'
                        '<p>Send a message or pick an example to see its predicted intent.</p></div>')
            for message in history:
                st.html(markup(message))
            if text:
                user = {"role": "user", "content": text}
                history.append(user)
                st.html(markup(user))
                api = os.environ.get("INTENTBOT_API_URL", "http://127.0.0.1:8000")
                with st.spinner("Classifying message…"):
                    result, error = chat(api, text, model)
                reply = {"role": "assistant", "content": error or result["reply"], "result": result}
                history.append(reply)
                st.html(markup(reply))
