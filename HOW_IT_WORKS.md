# How the chatbot works (plain-language guide)

This explains Lumi, the PDF chatbot you run with `streamlit run streamlit_rag_frontend.py`.

## Suggested reading order (about 1 hour)

1. **This guide**, top to bottom, to get the big picture.
2. **`langraph_rag_backend.py`**: the brain. Read it in its 5 numbered sections:
   1 the AI model, 2 PDFs, 3 tools, 4 the graph, 5 chat titles.
   Start with section 4 (the graph) if you only have 15 minutes: it's the heart of the app.
3. **`streamlit_rag_frontend.py`**: the screen. First read the note at the top about how
   Streamlit re-runs the file, then: helper functions, sidebar, main chat area.
4. **`ui_style.py`** and **`.streamlit/config.toml`**: just colours, skim them.

Every function has a one-line description right under its name, and the
tricky lines have a comment explaining why.

---

## The files that matter

| File | What it is, in one line |
|---|---|
| `streamlit_rag_frontend.py` | **The screen.** Sidebar, chat bubbles, PDF upload box. |
| `langraph_rag_backend.py` | **The brain.** Talks to OpenAI, runs the tools, remembers chats. |
| `ui_style.py` | **The look.** Chat bubble colours and shapes (a few lines of CSS). |
| `.streamlit/config.toml` | **The colours.** Streamlit reads this automatically. |
| `.env` | **Your secret keys.** Never uploaded to GitHub. |
| `.gitignore` | **The "don't upload" list.** Keeps `.env` (your keys) and `venv/` off GitHub. |
| `requirements.txt` | **The shopping list** of packages `pip install` needs. |
| `README.md` | **The project's front page** on GitHub. |

**Nothing is saved to files.** Chats, titles and PDFs live in the computer's memory (RAM)
only while the app runs. Each browser tab only sees its own chats. Stop the app or close
the tab and they're gone. That's on purpose, since this is a demo.

---

## What happens when you send a message

1. **You type** in the chat box. The screen file shows your bubble.
2. The screen file **sends your message to the brain** (`chatbot.stream(...)`), along
   with the chat's ID so the brain knows which conversation this is.
3. The brain's **`chat_node`** sends the whole conversation to OpenAI (model `gpt-6-luna`).
4. OpenAI either **answers directly**, or says **"I need a tool first"**, for example
   web search or "look in the PDF".
5. If it asked for a tool, the **`tools`** step runs it and hands the result back to
   `chat_node`, which asks OpenAI again. This loop repeats until OpenAI writes a final answer.
6. The answer **streams back word by word** to the screen.
7. LangGraph **remembers the conversation** in memory (`InMemorySaver`), labelled by the chat's ID.
8. If this was the chat's **first message**, the app asks OpenAI for a 3 to 5 word title
   and shows it as the page heading and in the sidebar.

The loop in steps 3 to 5 is the "graph":

```
START -> chat_node -> (needs a tool?) -> tools -> back to chat_node
                   -> (no tool needed) -> END
```

## What happens when you upload a PDF

1. The PDF is **read page by page** (`PyPDFLoader`).
2. The text is **cut into small pieces** of about 1000 characters (`RecursiveCharacterTextSplitter`).
3. Each piece is turned into a list of numbers that captures its meaning (**embeddings**).
4. The pieces are stored in a **FAISS index**, a fast "find similar text" search, kept in
   memory for that chat. Uploading a second PDF adds it to the same index.
5. When you ask about the PDF, `rag_tool` finds the **4 most similar pieces** and gives
   them to OpenAI to answer from.

---

## The tools the bot can use

- **Web search** (DuckDuckGo): current info from the internet.
- **rag_tool**: searches the PDFs uploaded in this chat.

---

## What I changed from the CampusX tutorial

| Change | Why |
|---|---|
| Updated `requirements.txt` | The old list couldn't install on Python 3.14 / LangChain 1.x. |
| Removed the calculator and stock price tools | Demo tools; one had a secret key written in the code. |
| `rag_tool` gets the chat ID from code | Before, the AI had to copy the ID from the prompt and could get it wrong. |
| Several PDFs per chat | Before, a second PDF replaced the first one. |
| Model from `.env` (`LLM_MODEL`) | Change the model without touching code (now `gpt-6-luna`). |
| `message_text()` helper | New OpenAI models send replies in small labelled pieces. This keeps only the text. |
| Tool errors don't crash the app | If web search fails, the AI is told and carries on. |
| Friendly message if OpenAI fails | E.g. when credits run out, visitors see a short message, not a red error box. |
| Today's date in the instructions | So "what's the date?" works without a web search. |
| Session-only memory | `InMemorySaver` + `st.session_state`: each visitor sees only their own chats. |
| AI chat titles, Lumi name, orange theme, Nunito font, welcome message | A cleaner, friendlier screen for new visitors. |
| Simpler, commented code | Easy to study and explain in interviews. |

---

## Interview one-liners

- **"What is LangGraph doing here?"** It runs a loop: the model either answers or asks for
  a tool, the tool runs, and the result goes back to the model until it's done.
- **"How does memory work?"** A checkpointer saves every conversation step, keyed by a
  thread (chat) ID. I use InMemorySaver for the demo; for production I'd swap in
  PostgresSaver, which is a one-line change.
- **"How does the PDF part work?"** RAG: split the PDF into chunks, embed them, store them
  in FAISS, and fetch the closest 4 chunks for each question.
- **"Why is the chat ID passed by code?"** Values the model shouldn't control are injected
  by the program, not written into the prompt.
