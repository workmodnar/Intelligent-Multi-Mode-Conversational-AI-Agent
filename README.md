# Intelligent Multi-Mode Conversational AI Agent

Production-ready Streamlit chat app with a LangGraph agent that routes each request to exactly one execution path:

- `GENERAL`: normal LLM response through Ollama.
- `WEB`: DuckDuckGo retrieval plus source-grounded summarization.
- `RAG`: ChromaDB retrieval over uploaded PDF, DOCX, and TXT files.

The app also stores multi-turn chat memory in SQLite so follow-up questions can use recent session context.

## Architecture

```text
Streamlit UI
  -> LangGraph Agent
  -> SQLite Memory Retrieval
  -> LLM Intent Router
  -> one of: General, Web Search, RAG Retrieval
  -> Response Generation
  -> SQLite Memory Storage
```

## Project Structure

```text
app.py
agent/
  graph.py
  llm.py
  memory.py
  rag_tool.py
  router.py
  state.py
  web_tool.py
utils/
  chunking.py
  document_loader.py
  embeddings.py
database/
  schema.sql
  chat_memory.db
  chroma_db/
uploads/
config.py
requirements.txt
.env.example
```

## Setup

1. Install Python 3.11 or newer.
2. Install Ollama from https://ollama.com.
3. Pull the configured model:

```bash
ollama pull llama3:8b
```

4. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Optional: copy `.env.example` to `.env` and adjust settings.

## Run

Start Ollama, then run:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit.

## Usage

- Ask general questions directly in the chat.
- Ask current or latest questions to trigger web search.
- Upload documents in the sidebar, click `Ingest Documents`, then ask document-specific questions.
- Use `New Chat` for a fresh session.
- Use `Clear Chat` to remove the active session from SQLite.
- Use `Clear Knowledge Base` to delete stored ChromaDB document vectors.

Each assistant response includes metadata with `mode_used` and `sources_used`.

## Testing

Basic syntax check:

```bash
python -m compileall app.py agent utils config.py tests
```

Automated core behavior tests:

```bash
python -m unittest discover -s tests -v
```

Manual smoke tests:

```text
Explain Artificial Intelligence.
Latest AI news today.
What is the leave policy?
Summarize the uploaded proposal.
What did I ask about before?
```

## Error Handling

The app returns user-friendly errors for missing Ollama access, unavailable web search, empty knowledge base, invalid uploads, parsing failures, ChromaDB failures, and SQLite failures.
