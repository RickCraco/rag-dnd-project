"""Embedding model shared by ingestion and retrieval: turns texts into normalized vectors."""
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "BAAI/bge-m3"
# Pinned commit: the one with the safetensors weights, missing from the main branch
EMBED_MODEL_REVISION = "9a0624b896d81da7492a910ffa53731274b6cf3d"

def load_embed_model() -> SentenceTransformer:
    embed_model = SentenceTransformer(EMBED_MODEL_NAME, revision=EMBED_MODEL_REVISION)

    return embed_model

def embed_texts(embed_model: SentenceTransformer, texts: str | list[str]) -> np.ndarray:
    embeddings = embed_model.encode(texts, normalize_embeddings=True)

    return embeddings