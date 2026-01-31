"""FastAPI backend for the Ableton RAG chatbot."""

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import get_settings
from src.rag.engine import AbletonRAGEngine, get_engine

logger = logging.getLogger(__name__)

# Request/Response models
class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    message: str = Field(..., min_length=1, max_length=2000, description="The question to ask")
    include_sources: bool = Field(default=True, description="Include source citations")


class SourceInfo(BaseModel):
    """Source document information."""

    page_number: int
    chapter: str
    section: str
    text_snippet: str
    relevance_score: float


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    answer: str
    sources: list[SourceInfo] = []


class HealthResponse(BaseModel):
    """Response model for health endpoint."""

    status: str
    vector_db: str | None = None
    collection: str | None = None
    vectors_count: int | None = None
    llm_model: str | None = None
    embedding_model: str | None = None
    error: str | None = None


# Global engine instance
_engine: AbletonRAGEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    global _engine
    logger.info("Starting Ableton RAG Chatbot API")

    # Initialize engine on startup
    try:
        _engine = get_engine()
        health = _engine.health_check()
        if health["status"] == "healthy":
            logger.info(f"Connected to vector store with {health.get('vectors_count', 0)} vectors")
        else:
            logger.warning(f"Vector store health check failed: {health.get('error')}")
    except Exception as e:
        logger.error(f"Failed to initialize engine: {e}")
        _engine = None

    yield

    logger.info("Shutting down Ableton RAG Chatbot API")


# Create FastAPI app
app = FastAPI(
    title="Ableton Live 12 RAG Chatbot",
    description="Ask any question about Ableton Live 12 using the official manual",
    version="0.1.0",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root() -> dict[str, str]:
    """Root endpoint with API info."""
    return {
        "name": "Ableton Live 12 RAG Chatbot",
        "version": "0.1.0",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check API and vector store health."""
    if _engine is None:
        return HealthResponse(
            status="unhealthy",
            error="Engine not initialized",
        )

    health = _engine.health_check()
    return HealthResponse(**health)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Chat with the Ableton manual.

    Send a question about Ableton Live 12 and get an answer
    with source citations from the official manual.
    """
    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail="RAG engine not initialized. Please run ingestion first.",
        )

    try:
        logger.info(f"Received question: {request.message[:100]}...")
        result = _engine.query(request.message)

        sources = []
        if request.include_sources:
            sources = [
                SourceInfo(
                    page_number=s.page_number,
                    chapter=s.chapter,
                    section=s.section,
                    text_snippet=s.text_snippet,
                    relevance_score=s.relevance_score,
                )
                for s in result.sources
            ]

        return ChatResponse(
            answer=result.answer,
            sources=sources,
        )

    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}",
        )


# For running directly with uvicorn
if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
