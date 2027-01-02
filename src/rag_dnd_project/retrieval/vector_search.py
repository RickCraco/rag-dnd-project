"""Find the chunks most similar to a query, using pgvector cosine distance."""

from sentence_transformers import SentenceTransformer
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session
from rag_dnd_project.embeddings import embed_texts, EMBED_MODEL_NAME, EMBED_MODEL_REVISION
from rag_dnd_project.database import Chunk

def check_embed_model(engine: Engine) -> None:
    """Stops if the saved embeddings don't come from the model in use."""
    statement = select(Chunk.embed_model, Chunk.embed_revision).distinct()

    with Session(engine) as session:
        rows = session.execute(statement).all()

    if not rows:
        raise RuntimeError("The chunks table is empty. Run: uv run python -m rag_dnd_project.ingestion.indexing")

    if rows != [(EMBED_MODEL_NAME, EMBED_MODEL_REVISION)]:
        raise RuntimeError("Embeddings are not from the current model in use. Run ingestion pipeline")


def search(query: str, embed_model: SentenceTransformer, engine: Engine, k: int = 3) -> list[tuple[str, float]]:

    embedded_query = embed_texts(embed_model=embed_model, texts=query)

    distance = Chunk.embedding.cosine_distance(embedded_query)
    statement = select(Chunk.text, distance).order_by(distance).limit(k)

    with Session(engine) as session:
        rows = session.execute(statement=statement).all()
    
    search_results = []

    for text, distance in rows:
        search_results.append((text, 1 - distance))

    return search_results