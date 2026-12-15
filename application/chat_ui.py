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
MODELS = {"adaptive": "Adaptive", "baseline": "Traditional ML", "distilbert": "DistilBERT", "pure_llm": "Pure LLM"}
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
        label = result.get("predicted_intent")
        known = result.get("prediction_available", bool(label))
        rejected = known and not result["accepted"]
        domain = "rejected" if rejected else DOMAIN.get(label, "neutral")
        theme = escape(domain.replace(" ", "-"), quote=True)
        confidence = result.get("confidence")
        model = escape(MODELS.get(result["model"], result["model"]))
        content += f'<div class="ib-meta {theme}">'
        if known and label:
            content += f'<span class="ib-pill">{escape(label)}</span>'
        if confidence is not None:
            content += f'<span>Confidence {confidence:.2%}</span>'
        content += f'<span>{model}</span></div><details class="ib-details {theme}"><summary>Prediction Details</summary>'
        content += f'<p><strong>{escape(result["status"])}</strong></p>'
        fields = {
            "Routing": " → ".join(result.get("routing_path", [])) or None,
            "Classification": result.get("classification_ms"),
            "Generation": result.get("generation_ms"),
            "End-to-end": result.get("end_to_end_ms"),
            "Input tokens": result.get("input_tokens"),
            "Output tokens": result.get("output_tokens"),
            "Total tokens": result.get("total_tokens"),
            "API calls": result.get("api_calls"),
            "API cost": result.get("api_cost"),
        }
        for name, value in fields.items():
            rendered = ("N/A" if value is None else
                        f"{value:.1f} ms" if name in ("Classification","Generation","End-to-end")
                        else str(value))
            content += f'<p>{name}: {escape(rendered)}</p>'
        if result.get("api_error"):
            content += f'<p>{escape(result["api_error"])}</p>'
        for candidate in result.get("top3", []):
            p = min(1.0, max(0.0, float(candidate["probability"])))
            content += (f'<div class="ib-prob"><span>{escape(candidate["intent"])}</span><span>{p:.2%}</span>'
                        f'<progress max="1" value="{p}" aria-label="{escape(candidate["intent"], quote=True)}"></progress></div>')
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


def compare():
    with st.form("ib_compare"):
        text = st.text_input("English request", max_chars=2000)
        submit = st.form_submit_button("Compare")
    if submit and text.strip():
        from concurrent.futures import ThreadPoolExecutor
        api = os.environ.get("INTENTBOT_API_URL", "http://127.0.0.1:8000")
        with st.spinner("Running both methods…"), ThreadPoolExecutor(2) as executor:
            futures = [executor.submit(chat, api, text.strip(), mode) for mode in ("adaptive","pure_llm")]
            st.session_state.ib_comparison = [future.result() for future in futures]
    comparison = st.session_state.get("ib_comparison")
    if comparison:
        for column, title, (result,error) in zip(st.columns(2),("Adaptive + LLM","Pure LLM"),comparison):
            with column:
                st.subheader(title)
                st.html(markup({"role":"assistant","content":error or result["reply"],"result":result}))
                if result:
                    for key in ("end_to_end_ms","input_tokens","output_tokens","total_tokens","api_calls","api_cost"):
                        st.write(key.replace("_"," ").capitalize(),result.get(key) if result.get(key) is not None else "N/A")
        left,right = (x[0] for x in comparison)
        if left and right and left["prediction_available"] and right["prediction_available"] and not (left["api_error"] or right["api_error"]):
            st.caption(f'Adaptive minus Pure LLM: {left["end_to_end_ms"]-right["end_to_end_ms"]:+.1f} ms.')
            if left["usage_complete"] and right["usage_complete"]:
                st.caption(f'Total tokens difference: {left["total_tokens"]-right["total_tokens"]:+d}.')
