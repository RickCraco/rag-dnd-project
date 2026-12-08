"""Embedding model shared by ingestion and retrieval: turns texts into normalized vectors."""
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

def load_embed_model() -> SentenceTransformer:
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    return embed_model

def embed_texts(embed_model: SentenceTransformer, texts: str | list[str]) -> np.ndarray:
    embeddings = embed_model.encode(texts, normalize_embeddings=True)

    return embeddings