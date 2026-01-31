#!/usr/bin/env python3
"""CLI script to run the PDF ingestion pipeline."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_settings
from src.ingestion.ingest import run_ingestion


def main():
    parser = argparse.ArgumentParser(
        description="Ingest Ableton Live 12 manual into vector store"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local Qdrant instead of cloud"
    )
    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Get settings
    settings = get_settings()

    # Override local setting if specified
    if args.local:
        settings.qdrant_local = True

    # Validate PDF exists
    if not settings.pdf_path.exists():
        logging.error(f"PDF not found at {settings.pdf_path}")
        logging.error("Please ensure the Ableton Live 12 manual PDF is in the data/ directory")
        sys.exit(1)

    # Run ingestion
    logging.info("=" * 60)
    logging.info("Ableton Live 12 Manual Ingestion Pipeline")
    logging.info("=" * 60)
    logging.info(f"PDF: {settings.pdf_path}")
    logging.info(f"Vector Store: {'Local' if settings.qdrant_local else 'Qdrant Cloud'}")
    logging.info(f"Collection: {settings.qdrant_collection_name}")
    logging.info(f"Chunk Size: {settings.chunk_size}")
    logging.info(f"Embedding Model: {settings.embedding_model}")
    logging.info("=" * 60)

    try:
        run_ingestion(settings)
        logging.info("Ingestion completed successfully!")
    except Exception as e:
        logging.error(f"Ingestion failed: {e}")
        raise


if __name__ == "__main__":
    main()
