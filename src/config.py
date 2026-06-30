"""Central config. Loaded from .env via pydantic-settings."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str
    anthropic_model: str = "claude-sonnet-4-6"
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    embed_dim: int = 1024

    # retrieval defaults — overridable per experiment
    top_k: int = 5
    chunk_chars: int = 800
    chunk_overlap: int = 100


settings = Settings()
