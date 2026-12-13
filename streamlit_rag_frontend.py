"""
THE SCREEN of the chatbot (built with Streamlit).

Run it with:  streamlit run streamlit_rag_frontend.py

How Streamlit works: every time you click or type, Streamlit runs this whole
file again from top to bottom. Anything that must survive between runs is
kept in st.session_state (a dictionary that Streamlit remembers for you).
"""

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langraph_rag_backend import (
    chatbot,
    generate_thread_title,
    get_thread_title,
    get_pdf_files,
    ingest_pdf,
    message_text,
)
from ui_style import apply_style

st.set_page_config(page_title="Lumi", page_icon="✨")
apply_style()

# Shown instead of a red error box if OpenAI fails (e.g. the API credits run out).
ERROR_MESSAGE = (
    "Lumi can't answer right now (the demo's AI credits may have run out). "
    "Please try again later."
)


# =====================================================================
# HELPER FUNCTIONS
# =====================================================================
def start_new_chat():
    """Make a new chat id, add it to this visitor's list, and clear the screen."""
    st.session_state["thread_id"] = str(uuid.uuid4())
    st.session_state["my_chats"].append(st.session_state["thread_id"])
    st.session_state["message_history"] = []


def open_chat(thread_id):
    """Switch to a past chat: load its saved messages from the backend."""
    st.session_state["thread_id"] = thread_id
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    history = []
    for msg in state.values.get("messages", []):
        text = message_text(msg)
        # Skip raw tool results and empty "I'm calling a tool" steps.
        if isinstance(msg, ToolMessage) or not text:
            continue
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        history.append({"role": role, "content": text})
    st.session_state["message_history"] = history


def chat_title(thread_id):
    """The name shown for a chat: its AI-written title, or "New chat"."""
    return get_thread_title(thread_id) or "New chat"


# =====================================================================
# FIRST RUN: set up session_state
# =====================================================================
# my_chats = the chat ids of THIS visitor only. Each browser tab has its own
# session_state, so two visitors never see each other's chats.
if "my_chats" not in st.session_state:
    st.session_state["my_chats"] = []
    start_new_chat()

thread_id = st.session_state["thread_id"]


# =====================================================================
# SIDEBAR
# =====================================================================
st.sidebar.title("✨ Lumi")

if st.sidebar.button("+ New chat", use_container_width=True):
    start_new_chat()
    st.rerun()  # run the file again so the screen shows the empty chat

# PDFs uploaded in this chat
pdf_files = get_pdf_files(thread_id)
if pdf_files:
    for pdf in pdf_files:
        st.sidebar.success(f"📄 {pdf['filename']} ({pdf['pages']} pages)")
else:
    st.sidebar.caption("No PDFs yet. Upload one to ask about it.")

uploaded_pdf = st.sidebar.file_uploader("Upload a PDF for this chat", type=["pdf"])
if uploaded_pdf and uploaded_pdf.name not in [pdf["filename"] for pdf in pdf_files]:
    try:
        with st.sidebar.status("Indexing PDF…"):
            ingest_pdf(uploaded_pdf.getvalue(), thread_id, uploaded_pdf.name)
    except Exception:
        st.sidebar.error(ERROR_MESSAGE)
        st.stop()  # stop here instead of crashing
    st.rerun()  # refresh so the new PDF shows in the list

# This visitor's chats, newest at the top. Clicking one opens it.
# Only chats that have a title (i.e. at least one message) are listed.
titled_chats = [c for c in reversed(st.session_state["my_chats"]) if get_thread_title(c)]
if titled_chats:
    st.sidebar.subheader("Your chats")
    for past_id in titled_chats:
        if st.sidebar.button(chat_title(past_id), key=past_id):
            open_chat(past_id)
            st.rerun()


# =====================================================================
# MAIN CHAT AREA
# =====================================================================
if st.session_state["message_history"]:
    st.title(chat_title(thread_id))  # the current chat's name, e.g. "Planning a Paris Trip"
else:
    # Empty chat: show a short welcome so new visitors know what Lumi can do.
    st.title("Hi, I'm Lumi ✨")
    st.markdown(
        "I can answer questions about **your PDFs** and **search the web** for you.\n\n"
        "**Try asking:**\n"
        "- What's the latest news about ISRO?\n"
        "- Explain what RAG is in simple words\n"
        "- Upload a PDF in the sidebar, then ask: *Summarise this document*"
    )

# Show the messages so far
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask Lumi about your PDFs, or anything else")

if user_input:
    # 1. Show your message and remember it
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Send it to the backend and show the answer word by word
    with st.chat_message("assistant"):

        def answer_stream():
            """Yield the AI's words as they arrive; show a box when a tool runs."""
            for chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config={"configurable": {"thread_id": thread_id}},
                stream_mode="messages",  # send pieces of messages as they are made
            ):
                if isinstance(chunk, ToolMessage):
                    st.status(f"🔧 Used `{chunk.name}`", state="complete")
                if isinstance(chunk, AIMessage):
                    yield message_text(chunk)

        try:
            ai_answer = st.write_stream(answer_stream())
        except Exception:
            st.error(ERROR_MESSAGE)
            st.stop()  # stop here instead of crashing

    # 3. Remember the answer
    st.session_state["message_history"].append({"role": "assistant", "content": ai_answer})

    # 4. First message in this chat? Ask the AI for a title, then refresh the sidebar.
    if get_thread_title(thread_id) is None:
        generate_thread_title(thread_id, user_input)
        st.rerun()
