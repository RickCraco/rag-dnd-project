"""Compose retrieval and generation into a single RAG answer."""

import numpy as np
from rag_dnd_project.embeddings import load_embed_model, embed_texts
from rag_dnd_project.ingestion.corpus import srd_spells
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase



embed_model = load_embed_model()
srd_embeddings = embed_texts(embed_model=embed_model, texts=srd_spells)


def search(query: str, embed_model: SentenceTransformer, texts: list[str], embeddings: np.ndarray, k: int = 3) -> list[tuple[str, float]]:

    embedded_query = embed_texts(embed_model=embed_model, texts=query)

    similarities = embeddings @ embedded_query
    indexes = np.argsort(similarities)[::-1][:k]

    search_results = [(texts[i], float(similarities[i])) for i in indexes]

    return search_results


SYSTEM_PROMPT = """Sei un assistente di Dungeons & Dragons, segui le seguenti regole:

1. Rispondi usando solo le informazioni presenti negli ESTRATTI forniti.
2. Se gli ESTRATTI NON contengono la risposta dillo esplicitamente, ma riporta ugualmente le informazioni pertinenti che contengono con il loro numero.
3. Indica il numero dell'ESTRATTO da cui prendi l'informazione.
4. Rispondi sempre in italiano."""


def build_messages(query: str, search_results: list[tuple[str, float]]) -> list[dict[str, str]]:
    excerpts = "\n".join(f"[{i}] {text}" for i, (text, _) in enumerate(search_results, start=1))
    user_content = f"Estratti:\n{excerpts}\n\nDomanda: {query}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def generate_answer(
    messages: list[dict[str, str]],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int = 500,
) -> str:
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    n = inputs["input_ids"].shape[1]
    new_tokens = output[0, n:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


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


LLM_NAME = "Qwen/Qwen3-4B"
tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
llm = AutoModelForCausalLM.from_pretrained(LLM_NAME)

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
    search_results = search(query, embed_model, srd_spells, srd_embeddings)
    for text, score in search_results:
        print(f"  {score:.3f}  {text.splitlines()[0]}")
    print()


answer, results = rag_answer(
    query="Quanti danni fa una palla di fuoco?",
    embed_model=embed_model,
    texts=srd_spells,
    embeddings=srd_embeddings,
    llm=llm,
    tokenizer=tokenizer
)


for text, score in results:
    print(f"{score:.3f}  {text.splitlines()[0]}")
print()
print(answer)