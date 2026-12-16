"""Chat presentation and session handling for the Streamlit frontend."""
import base64
from html import escape
import json
import os
from pathlib import Path
from uuid import uuid4

import streamlit as st

from application.client import chat, api_url
from markdown_it import MarkdownIt

ASSETS = Path(__file__).with_name("chat_assets")
# CLINC150 official domain taxonomy: github.com/clinc/oos-eval/blob/master/data/domains.json
DOMAIN = {
    label: domain for domain, labels in json.loads((ASSETS / "domains.json").read_text()).items()
    for label in labels
}
MODELS = {"distilbert": "Deep Learning", "adaptive": "Adaptive Routing", "pure_llm": "Pure LLM"}
MODEL_NAMES = {**MODELS, "baseline": "Traditional ML"}
MARKDOWN = MarkdownIt("commonmark").disable(["html_block", "html_inline", "image"])
EXAMPLES = {
    "Local tools": ("Check arithmetic and live time zones.", (
        "What is 7 x 7?", "What is 24 divided by 3?", "What time is it in London?", "What time is it in Tokyo?")),
    "Shopping list": ("Try these in order in one chat, then read the list again.", (
        "Add milk to my shopping list.", "Add eggs to my shopping list.",
        "What is on my shopping list?", "Remove milk from my shopping list.")),
    "Service cards": ("See the required integration. No real booking or lookup occurs.", (
        "Book a flight to Tokyo.", "What is the weather in London?")),
    "Language": ("Connect an LLM for generated answers. Offline replies use templates.", (
        "Tell me a joke.", "Hello, how are you?", "Translate good morning into French.", "How do I make pancakes?")),
    "Rejection": ("Compare local rejection with open-ended Pure LLM replies.", (
        "Explain quantum entanglement.", "Write a Python compiler.", "Remind me about my meeting at 3 pm.")),
}


DOMAIN_PROMPTS = json.loads((ASSETS / "quick_prompts.json").read_text(encoding="utf8"))
for domain, samples in DOMAIN_PROMPTS.items():
    EXAMPLES[domain.replace("_", " ").title()] = (
        "Selected examples for this domain. Inspect the predicted intent after sending.",
        tuple(samples.values()),
    )


def icon(name, css_class):
    data = base64.b64encode((ASSETS / f"{name}.svg").read_bytes()).decode()
    return f'<img class="{css_class}" src="data:image/svg+xml;base64,{data}" alt="">'


def brand():
    st.html(f'<div class="ib-brand">{icon("logo", "ib-logo")}<div>'
            '<h1>IntentBot</h1><p>Understand. Compare. Converse.</p></div></div>')


def render_service(result):
    card = result.get("service_card")
    if not card:
        return ""
    kind = result["response_type"]
    status = escape(result["service_status"])
    body = (f'<section class="ib-service"><div class="ib-service-title"><strong>{escape(card["icon"])} '
            f'{escape(card["display_name"])}</strong><span>{status}</span></div>'
            f'<div>{escape(card["domain"].replace("_"," ").title())} · {escape(result["service_name"])}</div>')
    if kind=="service_card":
        body += f'<p>{escape(card["description"])}</p>'
        if card["required_parameters"]:
            fields = "".join(f'<li>{escape(field)}</li>' for field in card["required_parameters"])
            body += f'<strong>Usually required</strong><ul>{fields}</ul>'
    for key,value in result.get("tool_result",{}).items():
        if isinstance(value,list):
            value = ", ".join(value) if value else "Empty"
        body += f'<div><strong>{escape(key)}</strong> · {escape(str(value))}</div>'
    return body+"</section>"


def markup(message):
    user = message["role"] == "user"
    result = message.get("result")
    author = "You" if user else "IntentBot"
    avatar = icon("user" if user else "bot", "ib-avatar")
    text = str(message["content"])
    body = escape(text) if user else MARKDOWN.render(text)
    content = f'<div class="ib-copy {"ib-md" if not user else ""}">{body}</div>'
    if result:
        label = result.get("predicted_intent")
        known = result.get("prediction_available", bool(label))
        rejected = known and not result["accepted"]
        domain = "rejected" if rejected else DOMAIN.get(label, "neutral")
        theme = escape(domain.replace(" ", "-"), quote=True)
        confidence = result.get("confidence")
        model = escape(MODELS.get(result["model"], result["model"]))
        content += render_service(result)
        content += f'<div class="ib-meta {theme}">'
        if known and label:
            content += f'<span class="ib-pill">{escape("Rejected" if rejected else label)}</span>'
        route = {"llm":"AI Generated","local_tool":"Local Tool","service_card":"Service Routing",
                 "rejection":"Rejected"}.get(result.get("response_type"))
        if route and result.get("response_source") != "template" and not rejected:
            content += f'<span>{route}</span>'
        if confidence is not None:
            content += f'<span>Confidence {confidence:.2%}</span>'
        if result.get("api_error"):
            content += '<span>Template fallback</span>' if result.get("response_source") == "template" else '<span>LLM unavailable</span>'
        content += f'<span>{model}</span></div><details class="ib-details {theme}"><summary>Prediction Details</summary>'
        content += f'<p><strong>{escape(result["status"])}</strong></p>'
        if rejected and label:
            content += f'<p>Rejected candidate: {escape(label)}</p>'
        fields = {
            "Response type": result.get("response_type"),
            "Service": result.get("service_name"),
            "Execution status": result.get("service_status"),
            "Tool execution": result.get("tool_ms"),
            "Routing": " → ".join(result.get("routing_path", [])) or None,
            "Classification": result.get("classification_ms"),
            "API first token": result.get("llm_first_token_ms"),
            "Complete generation": result.get("generation_ms"),
            "Joint LLM call": result.get("llm_ms") if result.get("mode") == "pure_llm" else None,
            "End-to-end": result.get("end_to_end_ms"),
            "Input tokens": result.get("input_tokens"),
            "Output tokens": result.get("output_tokens"),
            "Total tokens": result.get("total_tokens"),
            "API calls": result.get("api_calls"),
            "API cost": result.get("api_cost"),
        }
        for name, value in fields.items():
            rendered = ("N/A" if value is None else
                        f"{value:.1f} ms" if name in ("Classification","Tool execution","API first token","Complete generation","Joint LLM call","End-to-end")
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


def accepted_history(history):
    """Keep at most four accepted pairs; omit rejected input and failed turns."""
    prior = []
    for user, assistant in zip(history[::2], history[1::2]):
        result = assistant.get("result")
        if result and result["accepted"] and not result.get("api_error"):
            prior.extend({"role":m["role"],"content":m["content"][:2000]} for m in (user,assistant))
    return prior[-8:]


def send_example(text):
    st.session_state.ib_pending = text
    st.session_state.prompt_menu = False


def render_chat(history, connected):
    with st.container(key="ib_chat", gap=None):
        st.html('<div class="ib-section"><h2>Chat</h2><span>Intent recognition and conversation</span></div>')
        with st.container(key="ib_toolbar", horizontal=True, vertical_alignment="center"):
            model = st.selectbox("Model", list(MODELS) if connected else ["distilbert", "adaptive"], format_func=MODELS.__getitem__,
                                 key="ib_model", width=215, label_visibility="collapsed")
            with st.popover("Quick prompts", key="prompt_menu", on_change="rerun"):
                group = st.selectbox("Try a feature", list(EXAMPLES))
                hint, prompts = EXAMPLES[group]
                st.caption("Pure LLM answers freely. Labels are informational and tools stay off." if model == "pure_llm" else hint)
                for example in prompts:
                    st.button(example, key="ib_example_" + example, width="stretch",
                              on_click=send_example, args=(example,))
        if model == "pure_llm":
            st.caption("Open chat · Intent labels are informational. OOS means outside the 150 intents. No tools run.")
        transcript = st.container(key="ib_transcript", height=505, border=False, gap=None, autoscroll=True)
        with st.container(key="ib_composer"):
            typed = st.chat_input("Type a message...", max_chars=2000, key="ib_message")
        pending = st.session_state.pop("ib_pending", None)
        text = (typed or pending or "").strip()
        with transcript:
            if not history and not text:
                st.html(f'<div class="ib-empty">{icon("logo","ib-empty-logo")}<strong>How can I help?</strong>'
                        '<p>Ask a question or try a quick prompt.</p></div>')
            for message in history:
                st.html(markup(message))
            if text:
                prior = accepted_history(history)
                user = {"role":"user","content":text}
                history.append(user)
                st.html(markup(user))
                live = st.empty()
                chunks = []
                def on_chunk(chunk):
                    chunks.append(chunk)
                    live.html(markup({"role":"assistant","content":"".join(chunks)}))
                with st.spinner("Preparing reply…"):
                    result,error = chat(api_url(),text,model,prior,on_chunk if model!="pure_llm" else None,
                                        free_chat=model == "pure_llm", session_id=st.session_state.active, provider_headers=st.session_state.get("provider_headers"))
                live.empty()
                reply = {"role":"assistant","content":error or result["reply"],"result":result}
                history.append(reply)
                st.html(markup(reply))


def inspector(result):
    st.html('<div class="ib-section"><h2>Intent Inspector</h2><span>Latest response</span></div>')
    if not result:
        st.caption("Send a message to inspect its prediction and usage.")
        return
    label = result.get("predicted_intent")
    rejected = result["status"] == "Rejected"
    domain = "rejected" if rejected else DOMAIN.get(label,"neutral")
    display = domain.replace("_"," ").title() if domain not in ("neutral","rejected") else ("Out of scope" if rejected else "N/A")
    st.html(f'<div class="ib-meta {domain}"><span class="ib-pill">{escape("Rejected" if rejected else label or "N/A")}</span><span>{display}</span></div>')
    if result.get("api_error"):
        st.warning(result["api_error"])
    rows = [
        ("Status",result["status"]),
        ("Confidence",f'{result["confidence"]:.2%}' if result.get("confidence") is not None else None),
        ("Threshold",result.get("threshold")),
        ("Path"," → ".join(MODEL_NAMES.get(x,x) for x in result.get("routing_path",[]))),
        ("Classification",timing(result,"classification_ms")),
        ("API first token",timing(result,"llm_first_token_ms")),
        ("Complete generation",timing(result,"generation_ms")),
        ("Joint LLM call",timing(result,"llm_ms")) if result.get("mode") == "pure_llm" else None,
        ("Tool execution",timing(result,"tool_ms")),
        ("Total latency",timing(result,"end_to_end_ms")),
        ("Input / output",f'{value(result,"input_tokens")} / {value(result,"output_tokens")}'),
        ("Total tokens",result.get("total_tokens")),
        ("API calls",result.get("api_calls")),
    ]
    st.html('<dl class="ib-facts">' + ''.join(f'<div><dt>{escape(k)}</dt><dd>{escape(str(v if v is not None else "N/A"))}</dd></div>' for k,v in (row for row in rows if row is not None)) + '</dl>')
    st.markdown("**Top 3 model candidates**")
    if not result.get("top3"):
        st.caption("N/A")
    for candidate in result.get("top3",[]):
        p=max(0,min(1,float(candidate["probability"])))
        st.html(f'<div class="ib-prob {domain}"><span>{escape(candidate["intent"])}</span><span>{p:.1%}</span>'
                f'<progress max="1" value="{p}"></progress></div>')


def value(result,key):
    v=result.get(key)
    return "N/A" if v is None else v


def timing(result,key):
    n=result.get(key)
    return "N/A" if n is None else f"{n:.1f} ms"


def arena(connected):
    modes = list(MODELS) if connected else ["baseline", "distilbert", "adaptive"]
    config = st.session_state.get("provider_headers")
    from concurrent.futures import ThreadPoolExecutor
    st.title("Model Arena")
    st.caption("Includes Pure LLM. Comparing can send up to three paid requests." if connected else
               "Comparing three local classifiers. Connect a provider in LLM settings to include Pure LLM.")
    known = st.session_state.pop("arena_sample",None)
    if known:
        st.session_state.arena_text, st.session_state.arena_truth = known
    with st.form("ib_compare"):
        text = st.text_input("English request",max_chars=2000,key="arena_text")
        submit = st.form_submit_button("Compare All Models",type="primary")
    if submit and text.strip():
        truth = st.session_state.get("arena_truth")
        with st.spinner("Comparing the three models…"), ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(chat,api_url(),text.strip(),mode,session_id=uuid4().hex,provider_headers=config) for mode in modes]
            st.session_state.ib_comparison=[f.result() for f in futures]
        st.session_state.arena_run=st.session_state.get("arena_run",0)+1
        st.session_state.arena_compared=(text.strip(),truth[1] if truth and truth[0]==text.strip() else None)
    comparison=st.session_state.get("ib_comparison")
    if not comparison:
        return
    request, truth=st.session_state.arena_compared
    st.caption(request)
    labels={r["predicted_intent"] if r["accepted"] else "oos"
            for r,_ in comparison if r and r.get("prediction_available")}
    if len(labels)>1:
        st.info("The models disagree on the predicted intent.")
    vote_key=f"vote_{st.session_state.arena_run}"
    for column,mode,(result,error) in zip(st.columns(3),modes,comparison):
        with column, st.container(border=True):
            st.subheader(MODEL_NAMES[mode])
            st.html(markup({"role":"assistant","content":error or result["reply"],"result":result}))
            if result:
                st.caption(f'{result["status"]} · {timing(result,"end_to_end_ms")} · '
                           f'{value(result,"total_tokens")} tokens · {value(result,"api_calls")} calls')
                if truth is not None and result.get("prediction_available"):
                    effective=result["predicted_intent"] if result["accepted"] else "oos"
                    st.caption(f'Expected {truth} · {"Correct" if effective==truth else "Incorrect"}')
                if result.get("response_source") in ("llm","template","oos"):
                    if st.button("Prefer this reply",key="prefer_"+mode):
                        st.session_state[vote_key]=mode
    if vote_key in st.session_state:
        st.success("Your preference: "+MODELS[st.session_state[vote_key]])
