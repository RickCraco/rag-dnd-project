"""Rank texts by similarity to a query, using the dot product of normalized embeddings."""

import numpy as np
from sentence_transformers import SentenceTransformer
from rag_dnd_project.embeddings import embed_texts

def search(query: str, embed_model: SentenceTransformer, texts: list[str], embeddings: np.ndarray, k: int = 3) -> list[tuple[str, float]]:

    embedded_query = embed_texts(embed_model=embed_model, texts=query)

    similarities = embeddings @ embedded_query
    indexes = np.argsort(similarities)[::-1][:k]

    search_results = [(texts[i], float(similarities[i])) for i in indexes]

    return search_results