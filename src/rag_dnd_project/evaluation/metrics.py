import numpy as np
from sentence_transformers import SentenceTransformer
from rag_dnd_project.retrieval.vector_search import search

def is_hit(search_results: list[tuple[str, float]], expected: list[str]) -> bool:
    spells_names = []

    for text, _ in search_results:
        spells_names.append(text.splitlines()[0].strip())

    for spell in expected:
        if spell not in spells_names:
            return False
    
    return True


def hit_rate(
    questions: list[tuple[str, list[str]]],
    embed_model: SentenceTransformer,
    texts: list[str],
    embeddings: np.ndarray,
    k: int = 3
    ) -> float:

    successes = 0

    for question in questions:
        search_results = search(question[0], embed_model, texts, embeddings, k)
        hitted = is_hit(search_results, expected=question[1])

        if hitted is False:
            print(f"{question[0]}, {question[1]}")
        else:
            successes += 1
    
    return successes / len(questions)