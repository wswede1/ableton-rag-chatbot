# Ableton Live 12 RAG Chatbot

A RAG-powered chatbot that answers any question about Ableton Live 12 using the official 955-page manual. Built with LlamaIndex, FastAPI, and Streamlit.

## Features

- **Intelligent Q&A**: Ask natural language questions about Ableton Live 12
- **Source Citations**: Every answer includes references to specific manual sections and page numbers
- **Fast Vector Search**: Semantic search finds relevant content in milliseconds
- **Modern Stack**: LlamaIndex for RAG, FastAPI for the API, Streamlit for the UI
- **Flexible Deployment**: Run locally, with Docker, or deploy to the cloud

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Streamlit UI   │────▶│  FastAPI        │────▶│  LlamaIndex     │
│  (Chat Interface)     │  (REST API)     │     │  Query Engine   │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
                        ┌─────────────────┐              │
                        │  Qdrant         │◀─────────────┘
                        │  (Vector Store) │
                        └─────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager (recommended) or pip
- OpenAI API key
- Qdrant Cloud account (free tier) or local Qdrant

### 1. Install Dependencies

```bash
cd ableton-rag-chatbot

# With uv (recommended)
uv sync

# Or with pip
pip install -e .
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` with your API keys:

```env
# Required
OPENAI_API_KEY=sk-your-openai-api-key

# For Qdrant Cloud (recommended for production)
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key

# OR for local development
QDRANT_LOCAL=true
```

### 3. Run Ingestion (One-Time)

This processes the PDF and creates the vector index:

```bash
# With Qdrant Cloud
uv run python scripts/run_ingestion.py

# With local Qdrant
uv run python scripts/run_ingestion.py --local
```

This takes ~5-10 minutes depending on your connection speed.

### 4. Start the Application

**Terminal 1 - Backend API:**
```bash
uv run uvicorn src.api.main:app --reload
```

**Terminal 2 - Frontend:**
```bash
uv run streamlit run frontend/app.py
```

Open http://localhost:8501 in your browser.

## Project Structure

```
ableton-rag-chatbot/
├── pyproject.toml          # Dependencies and project config
├── .env.example            # Environment template
├── README.md               # This file
│
├── src/
│   ├── config.py           # Settings management (pydantic-settings)
│   ├── ingestion/
│   │   └── ingest.py       # PDF → chunks → embeddings → Qdrant
│   ├── rag/
│   │   └── engine.py       # LlamaIndex query engine
│   └── api/
│       └── main.py         # FastAPI REST endpoints
│
├── frontend/
│   └── app.py              # Streamlit chat interface
│
├── scripts/
│   └── run_ingestion.py    # CLI for PDF ingestion
│
├── data/
│   └── ableton_live_12_manual.pdf
│
├── Dockerfile
└── docker-compose.yml
```

## Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | **Required** |
| `QDRANT_URL` | Qdrant Cloud URL | - |
| `QDRANT_API_KEY` | Qdrant Cloud API key | - |
| `QDRANT_LOCAL` | Use local Qdrant | `false` |
| `QDRANT_LOCAL_PATH` | Local Qdrant storage path | `./data/qdrant_db` |
| `QDRANT_COLLECTION_NAME` | Vector collection name | `ableton_manual` |
| `LLM_MODEL` | OpenAI model for responses | `gpt-4o-mini` |
| `EMBEDDING_MODEL` | Embedding model | `text-embedding-3-small` |
| `API_HOST` | API bind host | `0.0.0.0` |
| `API_PORT` | API port | `8000` |

## API Endpoints

### POST /chat
Ask a question about Ableton Live 12.

**Request:**
```json
{
  "message": "How do I set up sidechain compression?",
  "include_sources": true
}
```

**Response:**
```json
{
  "answer": "To set up sidechain compression in Ableton Live 12...",
  "sources": [
    {
      "page_number": 452,
      "chapter": "24. Live Audio Effect Reference",
      "section": "24.8 Compressor",
      "text_snippet": "The Compressor device has a sidechain section...",
      "relevance_score": 0.92
    }
  ]
}
```

### GET /health
Check API and vector store health.

**Response:**
```json
{
  "status": "healthy",
  "vector_db": "connected",
  "collection": "ableton_manual",
  "vectors_count": 2047,
  "llm_model": "gpt-4o-mini",
  "embedding_model": "text-embedding-3-small"
}
```

## Deployment

### Docker Compose (Recommended)

```bash
# Start with Qdrant Cloud
docker-compose up --build

# Start with local Qdrant
docker-compose --profile local up --build
```

Access:
- Frontend: http://localhost:8501
- API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Cloud Deployment

#### Railway

1. Connect your GitHub repository
2. Add environment variables in the dashboard
3. Deploy the `api` service with port 8000
4. Deploy the `frontend` service with port 8501

#### Render

1. Create a new Web Service from your repo
2. Set build command: `pip install -e .`
3. Set start command: `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`
4. Add environment variables

#### Streamlit Cloud (Frontend Only)

1. Push to GitHub
2. Connect at share.streamlit.io
3. Set `API_URL` to your deployed backend

### Vercel (API Only)

Create `vercel.json`:
```json
{
  "builds": [{"src": "src/api/main.py", "use": "@vercel/python"}],
  "routes": [{"src": "/(.*)", "dest": "src/api/main.py"}]
}
```

## Development

### Running Tests

```bash
uv run pytest
```

### Code Formatting

```bash
uv run ruff check --fix .
uv run ruff format .
```

### Adding New Dependencies

```bash
uv add package-name
```

## Cost Estimates

| Component | Free Tier | Paid |
|-----------|-----------|------|
| **Qdrant Cloud** | 1GB storage | $25/mo for 4GB |
| **OpenAI Embeddings** | - | ~$0.02/1M tokens |
| **OpenAI GPT-4o-mini** | - | ~$0.15/1M input tokens |

Typical cost per query: **< $0.01**

## Troubleshooting

### "Vector store not initialized"
Run the ingestion script first:
```bash
uv run python scripts/run_ingestion.py
```

### "Could not connect to API"
Make sure the backend is running:
```bash
uv run uvicorn src.api.main:app --reload
```

### Slow responses
- Check your internet connection (for cloud services)
- Consider using local Qdrant for development
- Reduce `similarity_top_k` in config

### PDF parsing issues
The ingestion script uses `pypdf` which handles most PDFs well. If you encounter issues:
1. Try a different PDF version of the manual
2. Check the PDF isn't corrupted

## License

MIT

## Acknowledgments

- Ableton for the excellent manual
- LlamaIndex for the RAG framework
- OpenAI for embeddings and LLM
- Qdrant for the vector database
