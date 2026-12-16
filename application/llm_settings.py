"""Per-session provider setup. No credentials are written to disk."""
import streamlit as st
from application.client import check_connection
from application.connections import PROVIDERS, endpoint, headers


@st.dialog("Connect an LLM", width="medium")
def settings():
    st.write("Use a Chat Completions API key for generated replies and Pure LLM. Local tools work without one.")
    if st.session_state.get("provider_headers"):
        st.success("Connected for this session · " + st.session_state.provider_label)
        if st.button("Disconnect and clear key", width="stretch"):
            for name in ("provider_headers", "provider_label", "ib_comparison"):
                st.session_state.pop(name, None)
            st.rerun()
        return
    provider = st.selectbox("Provider", list(PROVIDERS))
    st.markdown(f"[Open the provider console]({PROVIDERS[provider][1]}) and create a limited API key. "
                "A chat subscription alone does not provide API access.")
    workspace = ""
    if provider.startswith("Qwen"):
        st.write("Use an API key from the selected region. The shared trial endpoint may incur charges.")
        with st.expander("Advanced settings · model and workspace"):
            model = st.text_input("Model ID", value="qwen-plus", key=f"model_{provider}").strip() or "qwen-plus"
            workspace = st.text_input("Workspace ID (optional)", key=f"workspace_{provider}",
                                      help="Leave blank for testing. Enter your own workspace ID for a dedicated endpoint.").strip()
        workspace = workspace or "trial"
        st.caption("Model · " + model)
    else:
        model = st.text_input("Model ID", placeholder="Exact ID from your provider", key=f"model_{provider}")
        st.caption("Choose a non-reasoning chat model with streaming and JSON support.")
    try:
        st.caption("Destination · " + endpoint(provider, workspace))
    except ValueError:
        st.error("Enter a valid workspace ID in Advanced settings or leave it blank.")
        return
    st.warning("The app server handles your key in memory. Use only a trusted deployment. Testing sends a short request that may incur charges. "
               "After connecting, prompts and recent accepted turns may go to this provider. Start a new chat for privacy.")
    with st.form(f"connect_provider_{provider}", clear_on_submit=True):
        key = st.text_input("API key", type="password", autocomplete="off")
        submit = st.form_submit_button("Test & connect", type="primary", width="stretch")
    if submit:
        try:
            config = headers(provider, workspace, model.strip(), key.strip())
        except ValueError as exc:
            st.error(str(exc))
            return
        with st.spinner("Checking provider…"):
            error = check_connection(config)
        if error:
            st.error(error)
            st.caption("401/403: check key and region. 400/404: check model and API support. 429: check quota.")
        else:
            st.session_state.provider_headers = config
            st.session_state.provider_label = provider + " · " + model.strip()
            st.session_state.pop("ib_comparison", None)
            st.rerun()
    st.caption("3. After connection, try “Tell me a joke.” Disconnect here to remove the session key. "
               "For a custom provider, see application/README.md.")
