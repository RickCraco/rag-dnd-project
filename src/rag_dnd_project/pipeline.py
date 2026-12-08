"""Compose retrieval and generation into a single RAG answer."""

import numpy as np
from rag_dnd_project.embeddings import load_embed_model, embed_texts
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

srd_spells = [
    (
        "Fireball\n"
        "3rd-level evocation\n"
        "Casting Time: 1 action\n"
        "Range: 150 feet\n"
        "Components: V, S, M (a tiny ball of bat guano and sulfur)\n"
        "Duration: Instantaneous\n"
        "A bright streak flashes from your pointing finger to a point you choose within range "
        "and then blossoms with a low roar into an explosion of flame. Each creature in a "
        "20-foot-radius sphere centered on that point must make a Dexterity saving throw. "
        "A target takes 8d6 fire damage on a failed save, or half as much damage on a successful one. "
        "The fire spreads around corners. It ignites flammable objects in the area that aren't "
        "being worn or carried.\n"
        "At Higher Levels. When you cast this spell using a spell slot of 4th level or higher, "
        "the damage increases by 1d6 for each slot level above 3rd."
    ),
    (
        "Fire Bolt\n"
        "Evocation cantrip\n"
        "Casting Time: 1 action\n"
        "Range: 120 feet\n"
        "Components: V, S\n"
        "Duration: Instantaneous\n"
        "You hurl a mote of fire at a creature or object within range. Make a ranged spell attack "
        "against the target. On a hit, the target takes 1d10 fire damage. A flammable object hit "
        "by this spell ignites if it isn't being worn or carried.\n"
        "This spell's damage increases by 1d10 when you reach 5th level (2d10), 11th level (3d10), "
        "and 17th level (4d10)."
    ),
    (
        "Cure Wounds\n"
        "1st-level evocation\n"
        "Casting Time: 1 action\n"
        "Range: Touch\n"
        "Components: V, S\n"
        "Duration: Instantaneous\n"
        "A creature you touch regains a number of hit points equal to 1d8 + your spellcasting "
        "ability modifier. This spell has no effect on undead or constructs.\n"
        "At Higher Levels. When you cast this spell using a spell slot of 2nd level or higher, "
        "the healing increases by 1d8 for each slot level above 1st."
    ),
    (
        "Healing Word\n"
        "1st-level evocation\n"
        "Casting Time: 1 bonus action\n"
        "Range: 60 feet\n"
        "Components: V\n"
        "Duration: Instantaneous\n"
        "A creature of your choice that you can see within range regains hit points equal to "
        "1d4 + your spellcasting ability modifier. This spell has no effect on undead or constructs.\n"
        "At Higher Levels. When you cast this spell using a spell slot of 2nd level or higher, "
        "the healing increases by 1d4 for each slot level above 1st."
    ),
    (
        "Magic Missile\n"
        "1st-level evocation\n"
        "Casting Time: 1 action\n"
        "Range: 120 feet\n"
        "Components: V, S\n"
        "Duration: Instantaneous\n"
        "You create three glowing darts of magical force. Each dart hits a creature of your choice "
        "that you can see within range. A dart deals 1d4 + 1 force damage to its target. The darts "
        "all strike simultaneously, and you can direct them to hit one creature or several.\n"
        "At Higher Levels. When you cast this spell using a spell slot of 2nd level or higher, "
        "the spell creates one more dart for each slot level above 1st."
    ),
    (
        "Shield\n"
        "1st-level abjuration\n"
        "Casting Time: 1 reaction, which you take when you are hit by an attack or targeted by "
        "the magic missile spell\n"
        "Range: Self\n"
        "Components: V, S\n"
        "Duration: 1 round\n"
        "An invisible barrier of magical force appears and protects you. Until the start of your "
        "next turn, you have a +5 bonus to AC, including against the triggering attack, and you "
        "take no damage from magic missile."
    ),
]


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