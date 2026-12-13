"""
THE BRAIN of the chatbot.

This file:
  1. connects to OpenAI (the AI model),
  2. turns uploaded PDFs into something searchable,
  3. defines the tools the AI can use (web search, PDF search),
  4. builds the LangGraph "graph" (the answer loop),
  5. makes short titles for chats.

Everything is kept in memory (RAM) only. Nothing is saved to files, so all
chats and PDFs disappear when the app stops. That's on purpose: it's a demo.

The screen (streamlit_rag_frontend.py) imports and uses the things defined here.
"""

import os
import tempfile
from datetime import datetime
from typing import Annotated, TypedDict
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Read the secret keys and settings from the .env file.
load_dotenv()


# =====================================================================
# 1. THE AI MODEL
# =====================================================================
# The model name comes from .env (LLM_MODEL), so you can change it
# without touching the code. If it's missing, use gpt-6-luna.
llm = ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-6-luna"))

# Embeddings turn a piece of text into a list of numbers that captures its
# meaning. Texts with similar meaning get similar numbers. That's how the
# PDF search finds the right paragraphs.
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# =====================================================================
# 2. PDFs: MAKE THEM SEARCHABLE
# =====================================================================
# Two dictionaries, both keyed by chat id:
pdf_indexes = {}  # chat id -> that chat's FAISS index (the searchable PDF pieces)
pdf_files = {}    # chat id -> list of PDFs uploaded in that chat


def get_pdf_files(thread_id):
    """Return the list of PDFs uploaded in this chat (empty list if none)."""
    return pdf_files.get(thread_id, [])


def ingest_pdf(file_bytes, thread_id, filename):
    """
    Add an uploaded PDF to this chat's index, in 3 steps:
      read the pages -> cut into pieces -> turn into numbers and store.
    """
    # PyPDFLoader needs a real file, so write the upload to a temporary file.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name
    try:
        # Step 1: read the PDF, one Document per page.
        pages = PyPDFLoader(temp_path).load()
    finally:
        os.remove(temp_path)

    # Step 2: cut the pages into pieces of about 1000 characters.
    # The 200-character overlap stops a sentence being lost at a cut.
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    for chunk in chunks:
        chunk.metadata["source_file"] = filename  # remember which PDF it came from

    # Step 3: turn the pieces into numbers and add them to the chat's index.
    # If the chat already has PDFs, the new one is ADDED, not replaced.
    if thread_id in pdf_indexes:
        pdf_indexes[thread_id].add_documents(chunks)
    else:
        pdf_indexes[thread_id] = FAISS.from_documents(chunks, embeddings)
    pdf_files.setdefault(thread_id, []).append({"filename": filename, "pages": len(pages)})


# =====================================================================
# 3. TOOLS THE AI CAN USE
# =====================================================================
# The AI reads each tool's name and docstring to decide when to use it.

# Web search, ready-made. "in-en" = results for India, in English.
search_tool = DuckDuckGoSearchRun(api_wrapper=DuckDuckGoSearchAPIWrapper(region="in-en"))


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """
    Retrieve relevant information from the PDFs uploaded in this chat.
    """
    # Which chat are we in? LangGraph passes the chat id in `config`.
    # Because `config` has the type RunnableConfig, it is hidden from the AI:
    # the AI only fills in `query`, so it can't pick the wrong chat.
    thread_id = config["configurable"]["thread_id"]
    index = pdf_indexes.get(thread_id)
    if index is None:
        return {"error": "No document indexed for this chat. Upload a PDF first."}

    # Find the 4 PDF pieces whose meaning is closest to the question.
    results = index.similarity_search(query, k=4)
    return {
        "query": query,
        "context": [doc.page_content for doc in results],
        "metadata": [doc.metadata for doc in results],
    }


tools = [search_tool, rag_tool]

# Tell the AI which tools exist, so it can ask for them.
llm_with_tools = llm.bind_tools(tools)


# =====================================================================
# 4. THE GRAPH (the answer loop)
# =====================================================================
#   START -> chat_node -> needs a tool? -> yes -> tools -> back to chat_node
#                                       -> no  -> END


class ChatState(TypedDict):
    """What the graph remembers: the list of messages in the chat.
    add_messages means new messages are ADDED to the list, not replacing it."""

    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    """Send the whole conversation to the AI. It either answers or asks for a tool."""
    # The AI doesn't know today's date, so we tell it in the instructions.
    now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p")
    system_prompt = SystemMessage(
        content=(
            f"You are Lumi, a friendly helpful assistant. Right now it is {now} (India time). "
            "For questions about the uploaded PDFs, call the `rag_tool`. Use web search "
            "for current information. If no document is available, ask the user to upload a PDF."
        )
    )
    response = llm_with_tools.invoke([system_prompt, *state["messages"]])
    return {"messages": [response]}


# Memory: the checkpointer remembers every step of every chat, labelled by
# chat id. InMemorySaver keeps it in RAM. (For a real product you'd swap in
# a database checkpointer such as PostgresSaver: a one-line change.)
checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
# ToolNode runs whichever tool the AI asked for. handle_tool_errors=True means:
# if a tool fails (e.g. web search is down), tell the AI instead of crashing the app.
graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)  # tool needed? go to "tools", else END
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# =====================================================================
# 5. CHAT TITLES
# =====================================================================
chat_titles = {}  # chat id -> title, e.g. "Planning a Paris Trip"


def message_text(message):
    """
    Get the plain text of a message.
    Newer OpenAI models send the reply as a list of pieces like
    [{"type": "text", "text": "Hello"}], so we join the text pieces.
    """
    if isinstance(message.content, str):
        return message.content
    return "".join(
        piece.get("text", "")
        for piece in message.content
        if isinstance(piece, dict) and piece.get("type") == "text"
    )


def get_thread_title(thread_id):
    """Return this chat's title, or None if it has none yet."""
    return chat_titles.get(thread_id)


def generate_thread_title(thread_id, first_message):
    """Ask the AI for a 3-5 word title for the chat, and save it."""
    try:
        response = llm.invoke(
            "Write a short title (3 to 5 words) for a chat that starts with this "
            f"message. Reply with the title only, no quotes.\n\n{first_message[:1000]}"
        )
        title = message_text(response).strip().strip('"')[:60]
    except Exception:
        title = ""
    if not title:
        title = first_message[:40]  # if the AI call fails, use the start of the message
    chat_titles[thread_id] = title
