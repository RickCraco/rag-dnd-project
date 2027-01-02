"""Saves chunks inside vector store."""
import numpy as np
from pathlib import Path
from sqlalchemy import Engine, delete
from sqlalchemy.orm import Session
from rag_dnd_project.embeddings import load_embed_model, embed_texts, EMBED_MODEL_NAME, EMBED_MODEL_REVISION
from rag_dnd_project.database import Chunk, get_engine, create_tables
from rag_dnd_project.ingestion.chunking import split_spells
from rag_dnd_project.ingestion.srd_pdf import load_spells_text
from rag_dnd_project.config import Settings


FILE_PATH = Path("data/srd_5.1.pdf")


def save_chunks(engine: Engine, texts: list[str], embeddings: np.ndarray) -> None:
    with Session(engine) as session, session.begin():
        session.execute(delete(Chunk))

        for text, embedding in zip(texts, embeddings.tolist(), strict=True):
            session.add(Chunk(
                text=text, 
                embedding=embedding, 
                embed_model=EMBED_MODEL_NAME, 
                embed_revision=EMBED_MODEL_REVISION
                )
            )


def main() -> None:
    engine = get_engine(Settings())
    create_tables(engine=engine)

    spells = load_spells_text(FILE_PATH)
    spells_list = split_spells(spells)

    embed_model = load_embed_model()
    srd_embeddings = embed_texts(embed_model=embed_model, texts=spells_list)

    save_chunks(engine=engine, texts=spells_list, embeddings=srd_embeddings)


if __name__ == "__main__":
    main()