"""Chat bubble styling. The main colours are in .streamlit/config.toml."""

import streamlit as st

_CSS = """
<style>
/* Your messages: light orange bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: #FED7AA;
    border-radius: 16px;
}
/* Bot messages: white bubble with a soft orange border */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background-color: #FFFFFF;
    border: 1px solid #FED7AA;
    border-radius: 16px;
}
</style>
"""


def apply_style() -> None:
    """Call once at the top of the app to load the bubble styling."""
    st.markdown(_CSS, unsafe_allow_html=True)
