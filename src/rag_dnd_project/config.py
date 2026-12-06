"""Central configuration: model names, file paths and retrieval/generation parameters."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class Settings:
    """Application settings: models, paths and pipeline parameters."""

    # --- Paths ---
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    index_dir: Path = PROJECT_ROOT / "data" / "index"

    # --- Embedding ---
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # --- Retrieval ---
    top_k: int = 3

    # --- Generation ---
    llm_model: str = "qwen3:4b"
    ollama_url: str = "http://localhost:11434"
    max_new_tokens: int = 500
    temperature: float = 0.0
