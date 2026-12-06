"""Data structures exchanged between modules (the contracts between ingestion, retrieval and generation)."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    """Raw piece of a document, a single unit indexed and retrieved"""

    id: str
    text: str
    source: str


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Retrieved chunk + score."""

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class RagAnswer:
    """LLM answer + search results."""

    generated_text: str
    search_results: tuple[SearchResult, ...]