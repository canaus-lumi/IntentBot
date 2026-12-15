"""Streamlit frontend; launch from the project root."""
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from application.chat_ui import ASSETS, brand, render_chat

st.set_page_config(page_title="IntentBot", layout="wide", initial_sidebar_state="collapsed")
st.html(ASSETS / "chat.css")
with st.container(key="ib_header"):
    brand()
render_chat()
