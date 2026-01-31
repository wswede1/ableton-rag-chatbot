"""Configuration management using pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI Configuration
    openai_api_key: str = Field(..., description="OpenAI API key")

    # Qdrant Configuration
    qdrant_url: str = Field(default="", description="Qdrant Cloud URL")
    qdrant_api_key: str = Field(default="", description="Qdrant API key")
    qdrant_collection_name: str = Field(
        default="ableton_manual", description="Collection name for vector store"
    )
    qdrant_local: bool = Field(
        default=False, description="Use local Qdrant instead of cloud"
    )
    qdrant_local_path: str = Field(
        default="./data/qdrant_db", description="Path for local Qdrant storage"
    )

    # LLM Configuration
    llm_model: str = Field(default="gpt-4o-mini", description="OpenAI model to use")
    embedding_model: str = Field(
        default="text-embedding-3-small", description="Embedding model to use"
    )

    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")

    # RAG Configuration
    chunk_size: int = Field(default=1024, description="Chunk size for text splitting")
    chunk_overlap: int = Field(default=128, description="Chunk overlap")
    similarity_top_k: int = Field(
        default=5, description="Number of similar chunks to retrieve"
    )

    # Paths
    data_dir: Path = Field(default=Path("data"), description="Data directory")
    pdf_filename: str = Field(
        default="ableton_live_12_manual.pdf", description="PDF filename"
    )

    @property
    def pdf_path(self) -> Path:
        """Get the full path to the PDF file."""
        return self.data_dir / self.pdf_filename

    @property
    def use_qdrant_cloud(self) -> bool:
        """Check if Qdrant Cloud should be used."""
        return not self.qdrant_local and bool(self.qdrant_url)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
