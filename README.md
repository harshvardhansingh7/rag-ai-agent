# Nexus AI RAG Assistant

A beginner-friendly Retrieval-Augmented Generation (RAG) chat application with a **FastAPI backend**, a **vanilla HTML/CSS/JS frontend**, and a **local FAISS vector index** built from a text knowledge base.

This project lets you ask questions in a chat UI. The backend retrieves relevant chunks from `data/knowledge.txt`, then sends those chunks to an LLM (via Groq) to generate a context-grounded answer.

---

## 1) Project Overview

This repository is a minimal full-stack RAG demo:

- **Frontend** (`frontend/`): Chat interface where users ask questions.
- **Backend** (`backend.py`): FastAPI server with one API endpoint (`POST /ask`).
- **RAG modules** (`rag/`):
  - Load and chunk documents.
  - Create embeddings and FAISS vector store.
  - Retrieve context and call an LLM.
- **Knowledge source** (`data/knowledge.txt`): Plain text input for retrieval.

At startup, the app loads the knowledge file, splits it into chunks, embeds chunks with Sentence Transformers, stores vectors in FAISS, and serves chat responses through the API.

---

## 2) Features

- ✅ Simple chat interface with typing indicator and quick prompts.
- ✅ FastAPI backend with CORS enabled (all origins).
- ✅ RAG flow with:
  - Text loading + recursive chunking.
  - Embedding generation (`all-MiniLM-L6-v2`).
  - FAISS similarity retrieval (`k=5`).
  - LLM answer generation through `langchain-groq`.
- ✅ Prompt template with behavior rules for greetings, identity questions, in-context answers, and out-of-scope handling.
- ✅ Beginner-readable code split into small modules.

---

## 3) Tech Stack

### Backend
- **Python**
- **FastAPI** + **Uvicorn**
- **Pydantic**
- **LangChain** (`langchain`, `langchain-community`, `langchain-groq`)
- **FAISS (CPU)** for local vector search
- **Sentence Transformers** (`all-MiniLM-L6-v2`)

### Frontend
- **HTML5**, **CSS3**, **Vanilla JavaScript**
- Font Awesome + Google Fonts (CDN)

### Data
- Plain text knowledge base: `data/knowledge.txt`

---

## 4) Folder Structure

```text
rag-ai-agent/
├── backend.py                  # FastAPI app and /ask endpoint
├── requirements.txt            # Python dependencies
├── data/
│   └── knowledge.txt           # Knowledge base used for retrieval
├── frontend/
│   ├── index.html              # Chat UI markup
│   ├── style.css               # Chat UI styles
│   └── script.js               # Frontend logic + API calls
└── rag/
    ├── __init__.py
    ├── document_loader.py      # Load and chunk knowledge file
    ├── vector_store.py         # Embeddings + FAISS index creation
    └── rag_pipeline.py         # Retriever + LLM + prompt orchestration
```

---

## 5) Installation / Setup

## Prerequisites

- Python **3.10+** recommended
- `pip`
- Internet access for:
  - Installing dependencies
  - Downloading embedding model (first run)
  - Calling Groq LLM API

### Step-by-step

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd rag-ai-agent
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # macOS/Linux
   # .venv\Scripts\activate   # Windows PowerShell
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set environment variables** (see full list below)
   ```bash
   export GROQ_API_KEY="your_groq_api_key"
   ```

5. **Run backend**
   ```bash
   uvicorn backend:app --reload --host 127.0.0.1 --port 8000
   ```

6. **Run frontend**
   - Option A (quick): open `frontend/index.html` directly in your browser.
   - Option B (recommended): serve the folder with a local static server:
     ```bash
     cd frontend
     python -m http.server 5500
     ```
     then open `http://127.0.0.1:5500`.

---

## 6) Environment Variables

This project currently requires one **runtime secret**:

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | API key used by `langchain_groq.ChatGroq` to call the LLM. |

### Optional/implicit

- `PYTHONUNBUFFERED=1` (optional for cleaner logs in containers).
- No `.env` loader is implemented in code right now, even though `python-dotenv` is listed in dependencies.

> If you want `.env` support, add `from dotenv import load_dotenv; load_dotenv()` in `backend.py` before initializing `ChatGroq`.

---

## 7) Running Locally

Start backend:

```bash
uvicorn backend:app --reload
```

Backend API docs will be available at:

- `http://127.0.0.1:8000/docs` (Swagger UI)

Then open frontend and ask questions.

### Request flow (simple)

1. User enters a question in browser.
2. Frontend sends `POST http://127.0.0.1:8000/ask` with JSON body.
3. Backend retrieves top-5 similar chunks from FAISS.
4. Backend injects chunks + question into prompt.
5. Groq-hosted LLM returns answer.
6. Frontend renders answer in chat.

---

## 8) API Details

### `POST /ask`

**Request body**

```json
{
  "question": "How does retrieval work in this project?"
}
```

**Response body**

```json
{
  "answer": "...generated response..."
}
```

### Notes

- Schema is defined using `QuestionRequest` (`question: str`).
- No authentication or rate limiting is implemented.
- Errors are minimally handled on frontend (generic fallback message).

---

## 9) Architecture Explanation

### Startup-time indexing

When `backend.py` is imported:

1. `DocumentLoader.load("data/knowledge.txt")`
2. `RecursiveCharacterTextSplitter` chunks content (`chunk_size=500`, `chunk_overlap=100`)
3. `VectorStore.create()` builds in-memory FAISS index using `all-MiniLM-L6-v2` embeddings
4. `RAGPipeline` is initialized with retriever + LLM + prompt

### Query-time inference

For each `/ask` call:

1. Retriever fetches top-`k=5` relevant chunks.
2. Context string is composed by joining chunk text.
3. Prompt template receives `{context}` and `{question}`.
4. `ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)` generates response.
5. `response.content` is returned.

### Why this design is beginner-friendly

- Clear separation of responsibilities.
- Very small number of files.
- Easy to swap components (LLM, chunking strategy, embedding model).

---

## 10) Important Scripts / Entry Points

There are no custom `package.json`/`Makefile` scripts in this repo.
Use these commands directly:

- Start API server:
  ```bash
  uvicorn backend:app --reload
  ```
- Serve frontend locally:
  ```bash
  cd frontend && python -m http.server 5500
  ```

---

## 11) Database / Models

### Database

This project does **not** use a traditional database (PostgreSQL/MySQL/MongoDB).

Instead, it uses:

- **FAISS vector index** in memory for semantic retrieval.
- Source data from a plain text file (`data/knowledge.txt`).

### Data models

- `QuestionRequest` (Pydantic model):
  - `question: str`

No ORM models, migrations, or persistent storage are currently implemented.

---

## 12) Authentication Flow

There is **no user authentication** in the current codebase.

- API endpoint `/ask` is public.
- CORS allows all origins (`*`).
- No API key checks for incoming clients.

Only outbound authentication exists:

- Backend authenticates to Groq using `GROQ_API_KEY`.

If you plan to deploy publicly, add auth (JWT/session/API keys), origin restrictions, and rate limiting before production use.

---

## 13) Deployment Instructions

### Minimal deployment (single service)

1. Set environment variable:
   - `GROQ_API_KEY`
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Run production server:
   ```bash
   uvicorn backend:app --host 0.0.0.0 --port 8000
   ```
4. Serve frontend as static files (Nginx, CDN, or simple static hosting).
5. Update `frontend/script.js` `API_URL` if backend is hosted on another domain.

### Recommended production hardening

- Use a process manager (systemd, supervisord, container orchestrator).
- Add reverse proxy (Nginx/Caddy) with HTTPS.
- Restrict CORS origins.
- Add request auth and rate limiting.
- Add monitoring/logging and health checks.
- Persist vector index or build indexing pipeline for larger corpora.

---

## 14) Troubleshooting

### `ModuleNotFoundError` / dependency issues
- Recreate venv and reinstall:
  ```bash
  rm -rf .venv
  python -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

### Groq authentication failures
- Ensure `GROQ_API_KEY` is exported in the same shell session running Uvicorn.
- Verify key validity on your Groq account.

### Slow first startup
- First embedding model download (`sentence-transformers/all-MiniLM-L6-v2`) may take time.

### CORS/API errors in browser
- Confirm backend is running on `http://127.0.0.1:8000`.
- If backend URL changes, update `API_URL` in `frontend/script.js`.

### Empty or weak answers
- Improve `data/knowledge.txt` quality and coverage.
- Tune chunk size/overlap and retrieval `k`.
- Review prompt instructions in `rag/rag_pipeline.py`.

---

## 15) Contributing Guide

Beginners can contribute quickly by following this path:

1. **Run the app locally** and ask sample questions.
2. Pick one small improvement:
   - Better error handling in frontend/API.
   - Add `.env` loading.
   - Add tests.
   - Add multi-file ingestion (PDF/Markdown).
   - Add authentication.
3. Create a branch and commit focused changes.
4. Open a pull request with:
   - What changed
   - Why it changed
   - How you tested it

### Suggested contribution standards

- Keep functions small and readable.
- Prefer explicit variable names.
- Add comments only where behavior is non-obvious.
- Keep user-facing messages professional and helpful.

---

## 16) Quick Improvement Roadmap

If you want to evolve this into a stronger production-ready RAG system:

- Add `.env` loading and config module.
- Add persistent vector storage and re-index command.
- Add source citations in responses.
- Add observability (structured logs, tracing, metrics).
- Add tests (unit + integration).
- Add auth + rate limiting.
- Move frontend API URL to configuration.

---
