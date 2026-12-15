"""Streamlit frontend; launch from the project root."""
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from application.chat_ui import ASSETS, brand, render_chat, compare

st.set_page_config(page_title="IntentBot", layout="wide", initial_sidebar_state="collapsed")
st.html(ASSETS / "chat.css")
with st.container(key="ib_header"):
    brand()
page = st.segmented_control("Workspace", ["Chatbot","Live Model Comparison","Dataset Explorer","Model Evaluation"],
                            default="Chatbot", selection_mode="single", label_visibility="collapsed") or "Chatbot"
if page == "Chatbot":
    render_chat()
elif page == "Live Model Comparison":
    compare()
elif page == "Dataset Explorer":
    import pandas as pd
    st.title(page)
    st.dataframe(pd.read_csv(ROOT/"source_code/statistics/split_summary.csv"))
    st.image(str(ROOT/"source_code/figures/01_split_sizes.png"))
    st.image(str(ROOT/"source_code/figures/03_text_length.png"))
    with st.expander("Intent catalog"):
        labels = pd.read_json(ROOT/"source_code/data/processed/label2id.json",typ="series")
        st.dataframe(labels.rename("Label ID"))
    split = st.selectbox("Split", ["train","val","test","oos_test"])
    st.dataframe(pd.read_csv(ROOT/f"source_code/data/processed/{split}.csv").head(20))
else:
    import pandas as pd
    import json
    st.title(page)
    for title, folder, file in [
        ("V1", "stage3_results", "classification_metrics.json"),
        ("Adaptive Routing", "adaptive_routing", "evaluation_results.json"),
        ("Uncertainty Detection", "uncertainty_analysis", "evaluation_results.json"),
        ("LLM Comparison", "llm_benchmark/runs", "evaluation_results.json"),
    ]:
        st.subheader(title)
        path = ROOT/"source_code"/folder/file
        if not path.exists():
            st.caption("Full live benchmark pending.")
            continue
        data = json.loads(path.read_text())
        if title == "LLM Comparison":
            for experiment, rows in data.items():
                st.caption(experiment.replace("_"," ").title())
                st.dataframe(pd.DataFrame({m:{k:v for k,v in r.items() if k != "by_scope"} for m,r in rows.items()}).T)
        else:
            st.dataframe(pd.DataFrame(data.get("metrics", data)).T)
        for figure in sorted((path.parent/"figures").glob("*.png")):
            st.image(str(figure))
