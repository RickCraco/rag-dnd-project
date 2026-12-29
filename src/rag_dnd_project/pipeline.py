"""Compose retrieval and generation into a single RAG answer."""

import numpy as np
from pathlib import Path
from rag_dnd_project.ingestion.chunking import split_spells
from rag_dnd_project.ingestion.srd_pdf import load_spells_text
from rag_dnd_project.embeddings import load_embed_model, embed_texts
from rag_dnd_project.retrieval.vector_search import search
from rag_dnd_project.generation.llm import load_llm_model, build_messages, generate_answer
from sentence_transformers import SentenceTransformer
from transformers import PreTrainedModel, PreTrainedTokenizerBase

FILE_PATH = Path("data/srd_5.1.pdf")

def rag_answer(
    query: str,
    embed_model: SentenceTransformer,
    texts: list[str],
    embeddings: np.ndarray,
    llm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    k: int = 3,
    max_new_tokens: int = 500,
) -> tuple[str, list[tuple[str, float]]]:
    search_results = search(query, embed_model, texts, embeddings, k)
    messages = build_messages(query, search_results)
    answer = generate_answer(messages, llm, tokenizer, max_new_tokens)
    return answer, search_results


def main() -> None:
    spells = load_spells_text(FILE_PATH)
    spells_list = split_spells(spells)

    embed_model = load_embed_model()
    srd_embeddings = embed_texts(embed_model=embed_model, texts=spells_list)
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
        search_results = search(query, embed_model, spells_list, srd_embeddings)
        for text, score in search_results:
            print(f"  {score:.3f}  {text.splitlines()[0]}")
        print()

    answer, results = rag_answer(
        query="Quanti danni fa una palla di fuoco?",
        embed_model=embed_model,
        texts=spells_list,
        embeddings=srd_embeddings,
        llm=llm,
        tokenizer=tokenizer,
    )

    for text, score in results:
        print(f"{score:.3f}  {text.splitlines()[0]}")
    print()
    print(answer)
