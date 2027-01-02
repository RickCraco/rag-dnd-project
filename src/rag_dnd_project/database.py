"""DB schemas for tables inside postgresql """

from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from pgvector.sqlalchemy import VECTOR
from sqlalchemy import URL, Engine, create_engine, text
from rag_dnd_project.config import Settings

class Base(DeclarativeBase):
    pass


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str]
    embedding: Mapped[list[float]] = mapped_column(VECTOR(1024))
    embed_model: Mapped[str]
    embed_revision: Mapped[str]



def get_engine(settings: Settings) -> Engine:
    url = URL.create(
        drivername="postgresql+psycopg",
        username=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
        host="localhost",
        port=5432,
        database=settings.postgres_db
    )

    return create_engine(url)


def create_tables(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    Base.metadata.create_all(engine)