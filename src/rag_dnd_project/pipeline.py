"""Compose retrieval and generation into a single RAG answer."""

from sqlalchemy import Engine
from rag_dnd_project.config import Settings
from rag_dnd_project.database import get_engine
from rag_dnd_project.embeddings import load_embed_model
from rag_dnd_project.retrieval.vector_search import search, check_embed_model
from rag_dnd_project.generation.llm import load_llm_model, build_messages, generate_answer
from sentence_transformers import SentenceTransformer
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def rag_answer(
    query: str,
    embed_model: SentenceTransformer,
    engine: Engine,
    llm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    k: int = 3,
    max_new_tokens: int = 500,
) -> tuple[str, list[tuple[str, float]]]:
    search_results = search(query, embed_model, engine, k)
    messages = build_messages(query, search_results)
    answer = generate_answer(messages, llm, tokenizer, max_new_tokens)
    return answer, search_results


def main() -> None:
    engine = get_engine(Settings())

    check_embed_model(engine)

    embed_model = load_embed_model()
    llm, tokenizer = load_llm_model()

    print(llm.dtype)
    print(llm.get_memory_footprint() / 1e9, "GB")
    print(llm.device)

    queries = [
        "Quanti danni fa una palla di fuoco?",
        "Come mi proteggo dai dardi magici?",
        "Quanti danni fa Lightning Bolt?",
        "Quale cura di più tra Cure Wounds e Healing Word?",
    ]

    for query in queries:
        print(query)
        search_results = search(query, embed_model, engine)
        for text, score in search_results:
            print(f"  {score:.3f}  {text.splitlines()[0]}")
        print()

    answer, results = rag_answer(
        query="Quanti danni fa una palla di fuoco?",
        embed_model=embed_model,
        engine=engine,
        llm=llm,
        tokenizer=tokenizer,
    )

    for text, score in results:
        print(f"{score:.3f}  {text.splitlines()[0]}")
    print()
    print(answer)
