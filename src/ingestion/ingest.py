"""PDF ingestion pipeline for Ableton Live 12 manual."""

import logging
import re
from pathlib import Path

from llama_index.core import Document, Settings as LlamaSettings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


def extract_chapter_info(text: str, page_num: int) -> dict:
    """Extract chapter and section info from text content."""
    metadata = {
        "page_number": page_num,
        "chapter": "",
        "section": "",
    }

    # Try to extract chapter number (e.g., "1. Welcome to Live", "24. Live Audio Effect Reference")
    chapter_match = re.search(r"^(\d+)\.\s+([^\n]+)", text, re.MULTILINE)
    if chapter_match:
        metadata["chapter"] = f"{chapter_match.group(1)}. {chapter_match.group(2).strip()}"

    # Try to extract section (e.g., "1.1 The Ableton Team", "24.8 Compressor")
    section_match = re.search(r"^(\d+\.\d+)\s+([^\n]+)", text, re.MULTILINE)
    if section_match:
        metadata["section"] = f"{section_match.group(1)} {section_match.group(2).strip()}"

    return metadata


def create_qdrant_client(settings: Settings) -> QdrantClient:
    """Create Qdrant client based on configuration."""
    if settings.use_qdrant_cloud:
        logger.info(f"Connecting to Qdrant Cloud at {settings.qdrant_url}")
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
    else:
        logger.info(f"Using local Qdrant at {settings.qdrant_local_path}")
        # Ensure directory exists
        Path(settings.qdrant_local_path).mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=settings.qdrant_local_path)


def configure_llama_settings(settings: Settings) -> None:
    """Configure global LlamaIndex settings."""
    LlamaSettings.llm = OpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
    )
    LlamaSettings.embed_model = OpenAIEmbedding(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )


def load_and_parse_pdf(pdf_path: Path) -> list[Document]:
    """Load PDF and parse into documents with metadata."""
    logger.info(f"Loading PDF from {pdf_path}")

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    reader = PDFReader()
    documents = reader.load_data(file=pdf_path)

    # Enhance documents with metadata
    enhanced_docs = []
    for i, doc in enumerate(documents):
        page_num = i + 1  # 1-indexed page numbers
        metadata = extract_chapter_info(doc.text, page_num)

        enhanced_doc = Document(
            text=doc.text,
            metadata={
                **doc.metadata,
                **metadata,
                "source": "Ableton Live 12 Manual",
                "file_name": pdf_path.name,
            },
        )
        enhanced_docs.append(enhanced_doc)

    logger.info(f"Loaded {len(enhanced_docs)} pages from PDF")
    return enhanced_docs


def create_index(
    documents: list[Document],
    settings: Settings,
    client: QdrantClient,
) -> VectorStoreIndex:
    """Create vector index from documents."""
    logger.info(f"Creating index with {len(documents)} documents")

    # Configure LlamaIndex
    configure_llama_settings(settings)

    # Create node parser for chunking
    node_parser = SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    # Create vector store
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection_name,
    )

    # Create storage context
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Build index
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        transformations=[node_parser],
        show_progress=True,
    )

    logger.info(f"Index created successfully with collection: {settings.qdrant_collection_name}")
    return index


def run_ingestion(settings: Settings | None = None) -> VectorStoreIndex:
    """Run the complete ingestion pipeline."""
    if settings is None:
        settings = get_settings()

    logger.info("Starting ingestion pipeline")

    # Create Qdrant client
    client = create_qdrant_client(settings)

    # Load and parse PDF
    documents = load_and_parse_pdf(settings.pdf_path)

    # Create index
    index = create_index(documents, settings, client)

    logger.info("Ingestion complete!")
    return index


def get_existing_index(settings: Settings | None = None) -> VectorStoreIndex:
    """Load existing index from Qdrant."""
    if settings is None:
        settings = get_settings()

    configure_llama_settings(settings)

    client = create_qdrant_client(settings)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection_name,
    )

    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    return index


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_ingestion()
