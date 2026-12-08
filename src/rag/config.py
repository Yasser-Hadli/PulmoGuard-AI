from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "pulmoguard_bts_2023"
    ollama_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    llm_model: str = "qwen3.5:9b"
    answer_model: str = "llama3:latest"
    reranker_mode: str = "jina_local"
    jina_api_key: str = ""
    jina_model: str = "jinaai/jina-reranker-v2-base-multilingual"
    chunk_target_words: int = 220
    chunk_overlap_words: int = 40
    candidate_k: int = 10
    top_k: int = 4
    mmr_lambda: float = 0.90
    rag_data_dir: Path = Path("data/rag")

    @property
    def raw_dir(self) -> Path:
        return self.rag_data_dir / "raw" / "bts_2023"

    @property
    def extracted_dir(self) -> Path:
        return self.rag_data_dir / "extracted"

    @property
    def chunks_dir(self) -> Path:
        return self.rag_data_dir / "chunks"

    @property
    def metadata_file(self) -> Path:
        return self.rag_data_dir / "metadata" / "documents.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
