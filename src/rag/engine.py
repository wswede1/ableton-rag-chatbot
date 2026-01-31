"""RAG query engine using LlamaIndex."""

import logging
from dataclasses import dataclass
from typing import Any

from llama_index.core import Settings as LlamaSettings, VectorStoreIndex
from llama_index.core.base.response.schema import Response
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class Source:
    """A source document with metadata."""

    page_number: int
    chapter: str
    section: str
    text_snippet: str
    relevance_score: float


@dataclass
class ChatResponse:
    """Response from the RAG engine."""

    answer: str
    sources: list[Source]
    raw_response: Response | None = None


class AbletonRAGEngine:
    """RAG engine for querying the Ableton Live 12 manual."""

    def __init__(self, settings: Settings | None = None):
        """Initialize the RAG engine."""
        self.settings = settings or get_settings()
        self._index: VectorStoreIndex | None = None
        self._query_engine: RetrieverQueryEngine | None = None

        # Configure LlamaIndex settings
        self._configure_llama()

    def _configure_llama(self) -> None:
        """Configure global LlamaIndex settings."""
        LlamaSettings.llm = OpenAI(
            model=self.settings.llm_model,
            api_key=self.settings.openai_api_key,
            temperature=0.1,  # Low temperature for factual responses
        )
        LlamaSettings.embed_model = OpenAIEmbedding(
            model=self.settings.embedding_model,
            api_key=self.settings.openai_api_key,
        )

    def _create_qdrant_client(self) -> QdrantClient:
        """Create Qdrant client based on configuration."""
        if self.settings.use_qdrant_cloud:
            return QdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
            )
        else:
            return QdrantClient(path=self.settings.qdrant_local_path)

    def _load_index(self) -> VectorStoreIndex:
        """Load the vector index from Qdrant."""
        if self._index is not None:
            return self._index

        logger.info("Loading index from Qdrant")
        client = self._create_qdrant_client()
        vector_store = QdrantVectorStore(
            client=client,
            collection_name=self.settings.qdrant_collection_name,
        )
        self._index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
        return self._index

    def _build_query_engine(self) -> RetrieverQueryEngine:
        """Build the query engine with custom configuration."""
        if self._query_engine is not None:
            return self._query_engine

        index = self._load_index()

        # Create retriever
        retriever = VectorIndexRetriever(
            index=index,
            similarity_top_k=self.settings.similarity_top_k,
        )

        # Create response synthesizer with custom prompt
        response_synthesizer = get_response_synthesizer(
            response_mode="compact",
            use_async=False,
        )

        # Build query engine
        self._query_engine = RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=response_synthesizer,
        )

        return self._query_engine

    def _extract_sources(self, response: Response) -> list[Source]:
        """Extract source information from response."""
        sources = []

        if not response.source_nodes:
            return sources

        for node in response.source_nodes:
            metadata = node.node.metadata or {}
            sources.append(
                Source(
                    page_number=metadata.get("page_number", 0),
                    chapter=metadata.get("chapter", ""),
                    section=metadata.get("section", ""),
                    text_snippet=node.node.text[:300] + "..."
                    if len(node.node.text) > 300
                    else node.node.text,
                    relevance_score=round(node.score or 0.0, 3),
                )
            )

        # Sort by relevance score descending
        sources.sort(key=lambda s: s.relevance_score, reverse=True)
        return sources

    def query(self, question: str) -> ChatResponse:
        """Query the RAG engine with a question.

        Args:
            question: The question to ask about Ableton Live 12

        Returns:
            ChatResponse with answer and sources
        """
        logger.info(f"Processing query: {question[:100]}...")

        query_engine = self._build_query_engine()

        # Add context to the query
        enhanced_query = f"""You are an expert on Ableton Live 12. Answer the following question 
using only the information provided in the context from the Ableton Live 12 manual.
Be specific and cite relevant sections when possible. If the answer is not in the context,
say so clearly.

Question: {question}"""

        response = query_engine.query(enhanced_query)

        # Extract sources
        sources = self._extract_sources(response)

        return ChatResponse(
            answer=str(response),
            sources=sources,
            raw_response=response,
        )

    def health_check(self) -> dict[str, Any]:
        """Check if the engine is healthy and connected."""
        try:
            client = self._create_qdrant_client()
            collection_info = client.get_collection(self.settings.qdrant_collection_name)

            return {
                "status": "healthy",
                "vector_db": "connected",
                "collection": self.settings.qdrant_collection_name,
                "vectors_count": collection_info.vectors_count,
                "llm_model": self.settings.llm_model,
                "embedding_model": self.settings.embedding_model,
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
            }


# Singleton instance for reuse
_engine_instance: AbletonRAGEngine | None = None


def get_engine() -> AbletonRAGEngine:
    """Get or create the RAG engine singleton."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = AbletonRAGEngine()
    return _engine_instance
