"""Central config. Loaded from .env via pydantic-settings."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str
    anthropic_model: str = "claude-sonnet-4-6"
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    # embeddings — Voyage AI. voyage-3.5 outputs 1024-d, which must match
    # embed_dim and VECTOR(...) in sql/schema.sql.
    voyage_api_key: str
    voyage_model: str = "voyage-3.5"
    embed_dim: int = 1024

    # retrieval defaults — overridable per experiment
    top_k: int = 5
    chunk_chars: int = 800
    chunk_overlap: int = 100


settings = Settings()
