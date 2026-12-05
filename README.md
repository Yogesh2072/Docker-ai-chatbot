# CHATBOT_AI

A RAG (Retrieval-Augmented Generation) chatbot built with **LangGraph**, **FastAPI**, **Qdrant**, **MongoDB** and **Redis/RQ**.

User queries are sent to a FastAPI server, queued with RQ, and processed by a background worker. A LangGraph workflow decides whether a query needs document retrieval, grades the retrieved chunks for relevance, and answers either from the indexed PDFs (with source and page citations) or from general knowledge. Conversation state is persisted in MongoDB, so follow-up questions keep their context.

## Architecture

```
PDF (data/) ──► ingestion/ingest.py ──► chunks + embeddings ──► Qdrant Vector Database

Client ──► FastAPI (rag_queue/server.py) ──► Redis queue (RQ) ──► RQ worker
                                                                     │
                                         ┌───────────────────────────┘
                                         ▼
                              LangGraph workflow (chatbot_main/rag_graph.py)
                                router ─► retrieve ─► grade_documents ─► rag_response
                                   │                        └──────────► no_relevant_documents
                                   └──► general_response
                                         │
                       Qdrant (vectors) ◄┘└► MongoDB (checkpoints / chat history)
```

## Project structure

```
CHATBOT_AI/
├── chatbot_main/
│   ├── __init__.py
│   └── rag_graph.py        # LangGraph RAG workflow with MongoDB checkpointer
├── ingestion/
│   ├── __init__.py
│   └── ingest.py           # Loads a PDF, chunks and embeds it into Qdrant
├── data/                   # Put your PDFs here (not committed to git)
├── rag_queue/
│   ├── __init__.py
│   ├── main.py             # Entry point: starts the FastAPI server
│   ├── server.py           # API routes
│   ├── client/
│   │   └── rq_client.py    # Redis / RQ queue connection
│   └── queues/
│       └── worker.py       # Simple RAG query job
├── Dockerfile              # One image for the API, worker and ingest job
├── docker-compose.yml      # Full stack: infra + ingest + worker + api
├── requirements.txt
├── .env.example
└── README.md
```

## Prerequisites

- Python 3.11+
- Docker and Docker Compose
- An OpenAI API key
- A PDF to chat with

## Run everything with Docker (recommended)

```bash
cp .env.example .env          # then add your OPENAI_API_KEY
docker compose up -d --build  # http://localhost:8001
```

This starts six services:

| Service | What it does |
|---------|--------------|
| `valkey`, `mongodb`, `vector-db` | Redis queue, chat history, vector store |
| `ingest` | One-shot job: embeds `data/nodejs.pdf`, then exits. Skips PDFs already embedded, so it is cheap on every `up` |
| `worker` | RQ worker that runs the LangGraph jobs |
| `api` | FastAPI server on port 8001 |

`api` and `worker` wait for `ingest` to finish, because they need the Qdrant collection to exist.

```bash
docker compose logs -f api worker                                         # follow logs
docker compose run --rm ingest python -m ingestion.ingest data/other.pdf  # ingest another PDF from data/
docker compose up -d --build api worker                                   # rebuild after code changes
docker compose down                                                       # stop (data is kept in volumes)
```

Inside the compose network, services reach each other by name (`valkey`, `mongodb`, `vector-db`), so `docker-compose.yml` overrides `REDIS_URL`, `QDRANT_URL` and `DB_URI`. Your `.env` only needs the API key.

## Local setup (without Docker for the app)

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd CHATBOT_AI

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# then edit .env and add your OPENAI_API_KEY

# 4. Start only Redis (Valkey), MongoDB and Qdrant
docker compose up -d valkey mongodb vector-db
```

## Ingesting documents

The chatbot answers from a Qdrant collection named `learning_rag`, which must be populated before you start the server.

```bash
# Ingest the default PDF (data/nodejs.pdf)
python -m ingestion.ingest

# Or ingest any other PDF
python -m ingestion.ingest path/to/your.pdf
```

The script splits the PDF into 1,000-character chunks (400-character overlap), embeds them with `text-embedding-3-large`, and stores them in Qdrant. Ingestion is idempotent: each chunk is tagged with the PDF's SHA-256 hash, so re-running on an unchanged file is skipped (no embedding cost), and a changed file has its old chunks replaced.

If you ingest a document on a different topic, update `KNOWLEDGE_BASE_DESCRIPTION` in `chatbot_main/rag_graph.py` so the router knows when to search the documents.

## Running

Run each command from the project root, in its own terminal.

```bash
# macOS only: needed so RQ can fork worker processes
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES

# Start the RQ worker
rq worker

# Start the API server (http://127.0.0.1:8001)
python -m rag_queue.main
```

## API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| POST | `/chat?query=...` | Queues a simple RAG query and returns a `job_id` |
| GET | `/run-chatbot?user_input=...` | Queues a query through the full LangGraph workflow and returns a `job_id` |
| GET | `/job-status?job_id=...` | Returns the result of a queued job |

Interactive API docs are available at http://127.0.0.1:8001/docs.

### Example

```bash
curl "http://127.0.0.1:8001/run-chatbot?user_input=What%20is%20Express%20middleware%3F"
# {"status": "queued", "job_id": "<id>"}

curl "http://127.0.0.1:8001/job-status?job_id=<id>"
```

## Tech stack

- **LangGraph / LangChain**: workflow orchestration and LLM calls
- **OpenAI**: chat models and `text-embedding-3-large` embeddings
- **Qdrant**: vector database
- **MongoDB**: LangGraph checkpoint storage
- **Redis (Valkey) + RQ**: background job queue
- **FastAPI + Uvicorn**: HTTP API
