# ✨ Lumi: an agentic RAG chatbot built with LangGraph

Lumi is a chatbot that can **answer questions about your PDFs** and **search the web**,
deciding on its own which tool to use. It's built with LangGraph, OpenAI and Streamlit.

**Live demo:** _add your Streamlit link here_

## What it can do

- 📄 **Chat with your PDFs**: upload one or more PDFs and ask questions about them (RAG).
- 🔍 **Web search**: looks up current information when it needs to.
- 🧠 **Remembers the conversation** within each chat.
- 🏷️ **Auto chat titles**: each chat gets a short AI-written name.
- 🔒 **Private per visitor**: each browser session only sees its own chats; nothing is stored after you leave.

## How it works

```
             ┌──────────────┐  needs a tool?  ┌────────────────────────┐
START ─────▶ │  chat_node   │ ──── yes ─────▶ │ tools                  │
             │ (OpenAI LLM) │ ◀───────────────│ • web search (DDG)     │
             └──────┬───────┘                 │ • rag_tool (PDF search)│
                    │ no                      └────────────────────────┘
                    ▼
                   END
```

1. Your message goes to **`chat_node`**, which sends the conversation to the LLM.
2. The LLM either answers, or asks for a tool. LangGraph's `tools_condition` routes the request.
3. The **ToolNode** runs the tool and sends the result back to the LLM. This repeats until it can answer.
4. The answer streams back to the Streamlit UI word by word.

**PDF pipeline (RAG):** PyPDFLoader → split into 1000-character chunks (200 overlap) →
OpenAI embeddings (`text-embedding-3-small`) → FAISS index per chat → top 4 chunks per question.

## What I added beyond the tutorial

This started from the CampusX "Agentic AI using LangGraph" chatbot. I added:

- **Several PDFs per chat** (the original replaced the first PDF when you uploaded a second).
- **The chat ID is injected by code, not by the prompt.** `rag_tool` gets the thread ID from LangGraph's
  `RunnableConfig`, which is hidden from the LLM, so the model can't search the wrong chat's documents.
- **Tool errors don't crash the app** (`ToolNode(handle_tool_errors=True)`): if web search fails, the LLM is told and carries on.
- **Today's date in the system prompt**, so date questions don't need a web search.
- **Per-session privacy** with `InMemorySaver` + Streamlit `session_state`.
- **Model set from `.env`** (`LLM_MODEL`), upgraded to `gpt-6-luna`, with handling for its
  content-block message format.
- **AI-generated chat titles**, a custom theme, and a simplified, commented codebase.
- Fixed dependencies for Python 3.14 and LangChain/LangGraph 1.x.

## Run it locally

```bash
git clone <this repo>
cd <repo folder>
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file:

```
OPENAI_API_KEY=your-key-here
LLM_MODEL=gpt-6-luna
```

Then run:

```bash
streamlit run streamlit_rag_frontend.py
```

## Files

| File | What it does |
|---|---|
| `langraph_rag_backend.py` | LLM, PDF indexing, tools, the LangGraph graph, chat titles |
| `streamlit_rag_frontend.py` | The Streamlit user interface |
| `ui_style.py`, `.streamlit/config.toml` | Colours and chat bubble styling |
| `HOW_IT_WORKS.md` | A plain-language walkthrough of the code |

## Roadmap

- Show sources (file + page) under each answer
- Email drafts with human approval (LangGraph `interrupt()`)
- Login and persistent storage (Supabase: PostgresSaver + pgvector)
- Evaluation with a test question set (RAGAS) and LangSmith tracing

## Tech stack

LangGraph · LangChain · OpenAI (gpt-6-luna, text-embedding-3-small) · FAISS · DuckDuckGo search · Streamlit
