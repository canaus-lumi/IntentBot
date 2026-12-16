"""IntentBot Streamlit workspace."""
import json
from pathlib import Path
import sys
from uuid import uuid4

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from application.chat_ui import ASSETS, DOMAIN, arena, brand, inspector, render_chat
from application.client import status
from application.llm_settings import settings
from application.service_dispatch import REGISTRY

PAGES = ("Chat","Model Arena","Intent Explorer","Model Evaluation")
SRC = ROOT/"source_code"


def go(page):
    st.session_state.page = page


def new_chat():
    key = uuid4().hex
    st.session_state.threads[key] = []
    st.session_state.active = key
    st.session_state.pop("ib_pending",None)
    go("Chat")


def example(text,intent,arena_mode=False):
    if arena_mode:
        st.session_state.arena_sample=(text,(text,intent))
        go("Model Arena")
    else:
        st.session_state.ib_pending=text
        go("Chat")


@st.cache_data
def dataset(split):
    return pd.read_csv(SRC/f"data/processed/{split}.csv",keep_default_na=False)


def explorer():
    st.title("Intent Explorer")
    st.caption("150 CLINC150 intents · 10 domains · real dataset examples")
    with st.container(border=True):
        st.subheader("OOS Challenge")
        data=dataset("oos_test")
        draw = st.button("Draw another OOS sample")
        if "oos_sample" not in st.session_state or draw:
            st.session_state.oos_sample=data.sample(1).iloc[0].text
        text=st.session_state.oos_sample
        st.text(text)
        st.button("Try in Chat",key="oos_try",on_click=example,args=(text,"oos"))
        st.button("Compare labeled sample",key="oos_compare",on_click=example,args=(text,"oos",True))
    counts=pd.Series([item["response_type"] for item in REGISTRY.values()]).value_counts()
    type_names={"llm":"LLM Generation","local_tool":"Local Tool","service_card":"Service Card"}
    with st.expander("Service distribution",expanded=True):
        st.bar_chart(counts.rename(index=type_names).rename("Intent count"),horizontal=True)
        st.caption(" · ".join(f"{type_names[k]} {counts[k]}" for k in type_names))
    domains=["All domains",*sorted(set(DOMAIN.values()))]
    a,b,c=st.columns(3)
    query=a.text_input("Search intent")
    domain=b.selectbox("Domain",domains,format_func=lambda v:v.replace("_"," ").title())
    response_type=c.selectbox("Response type",["all",*type_names],format_func=lambda k:type_names.get(k,"All types"))
    matches=[k for k,v in sorted(DOMAIN.items()) if (domain==domains[0] or v==domain)
             and (response_type=="all" or REGISTRY[k]["response_type"]==response_type)
             and query.strip().lower().replace(" ","_") in k]
    if not matches:
        st.info("No intents match that search.")
        return
    if st.button("Draw a random intent"):
        import random
        st.session_state.explorer_random=random.choice(matches)
        st.session_state.intent_page=0
    picked=st.session_state.get("explorer_random")
    if picked in matches:
        matches=[picked]+[k for k in matches if k!=picked]
    page=st.selectbox("Results page",range((len(matches)+8)//9),format_func=lambda i:str(i+1),key="intent_page")
    for i in range(page*9,min(page*9+9,len(matches)),3):
        for col,intent in zip(st.columns(3),matches[i:min(i+3,page*9+9)]):
            with col,st.container(border=True):
                st.html(f'<div class="ib-meta {DOMAIN[intent]}"><span class="ib-pill">{intent}</span></div>')
                st.caption(DOMAIN[intent].replace("_"," ").title())
                record=REGISTRY[intent]
                st.caption(f'{type_names[record["response_type"]]} · {record["service_name"]}')
                st.caption("Tool available" if record["tool_available"] else
                           "Not Connected" if record["response_type"]=="service_card" else "Language response")
                text=record["examples"][0]
                st.text(text)
                st.button("Try in Chat",key=f"try_{intent}",on_click=example,args=(text,intent))
                st.button("Compare sample",key=f"compare_{intent}",on_click=example,args=(text,intent,True))


def evaluation():
    st.title("Model Evaluation")
    st.subheader("Live session")
    records=[m["result"] for thread in st.session_state.threads.values() for m in thread if m.get("result")]
    records+= [r for r,_ in st.session_state.get("ib_comparison",[]) if r]
    for col,(label,value) in zip(st.columns(3),[
        ("Measured replies",len(records)),("API calls (dispatch)",sum(r.get("api_calls",0) for r in records)),
        ("Reported tokens",sum(r.get("total_tokens") or 0 for r in records))]):
        col.metric(label,value)
    st.caption("Current chat histories and latest arena run. Missing provider usage is excluded. Live prompts have no accuracy label.")
    st.subheader("Offline experiments")
    for title,folder,file,fig_folder in [
        ("V1","stage3_results","classification_metrics.json","figures/stage3"),
        ("Adaptive Routing","adaptive_routing","evaluation_results.json","adaptive_routing/figures"),
        ("Uncertainty Detection","uncertainty_analysis","evaluation_results.json","uncertainty_analysis/figures"),
        ("LLM Comparison","llm_benchmark/runs","evaluation_results.json","llm_benchmark/runs/figures"),
    ]:
        with st.expander(title,expanded=title=="V1"):
            path=SRC/folder/file
            if not path.exists():
                st.caption("No saved result.")
                continue
            data=json.loads(path.read_text())
            if title=="LLM Comparison":
                for name,rows in data.items():
                    st.caption(name.title())
                    st.dataframe(pd.DataFrame(rows).T.drop(columns=["by_scope"],errors="ignore"))
            else:
                st.dataframe(pd.DataFrame(data.get("metrics",data)).T)
                if title=="V1":
                    st.dataframe(pd.DataFrame(json.loads((path.parent/"oos_test_metrics.json").read_text())).T)
            figures=sorted((SRC/fig_folder).glob("*.png"))
            if figures:
                selected=st.selectbox("Figure",figures,format_func=lambda p:p.stem.replace("_"," "),key=title)
                st.image(str(selected))


st.set_page_config(page_title="IntentBot",layout="wide")
st.html(ASSETS/"chat.css")
st.html(ASSETS/"workspace.css")
if "threads" not in st.session_state:
    st.session_state.threads={}
    new_chat()
page=st.session_state.page
columns=st.columns([1.55,5,2.4] if page=="Chat" else [1.55,7.4],gap="medium")
with columns[0],st.container(key="ib_sidebar"):
    brand()
    st.button("＋ New chat",type="primary",width="stretch",on_click=new_chat)
    st.caption("WORKSPACE")
    for label in PAGES:
        with st.container(key="nav_"+label.lower().replace(" ","_")+("_selected" if page==label else "")):
            st.button(label,width="stretch",key=f"nav_button_{label}",on_click=go,args=(label,))
    health = status()
    connected = bool(st.session_state.get("provider_headers") or health.get("llm_configured"))
    if st.button("LLM settings", width="stretch", icon=":material/key:"):
        settings()
    if not health:
        st.error("Backend unavailable")
    elif connected:
        st.caption("LLM · " + st.session_state.get("provider_label", health["llm_status"]))
        st.caption("Remote calls may incur charges.")
    else:
        st.caption("Local mode · no API key needed")
    st.caption("HISTORY")
    for key,thread in reversed(list(st.session_state.threads.items())):
        title=thread[0]["content"] if thread else "New conversation"
        if st.button(title[:29]+("…" if len(title)>29 else ""),width="stretch",key=key):
            st.session_state.active=key
            go("Chat")
            st.rerun()

with columns[1]:
    if page=="Chat":
        render_chat(st.session_state.threads[st.session_state.active], connected)
    elif page=="Model Arena":
        arena(connected)
    elif page=="Intent Explorer":
        explorer()
    else:
        evaluation()
if page=="Chat":
    history=st.session_state.threads[st.session_state.active]
    result=next((m["result"] for m in reversed(history) if m.get("result")),None)
    with columns[2],st.container(key="ib_inspector"):
        inspector(result)
