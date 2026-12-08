"""Compose retrieval and generation into a single RAG answer."""

import numpy as np
from sentence_transformers import SentenceTransformer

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


embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
srd_embeddings = embed_model.encode(srd_spells, normalize_embeddings=True)


def search(query: str, embed_model: SentenceTransformer, texts: list[str], embeddings: np.ndarray, k: int = 3) -> list[tuple[str, float]]:

    embedded_query = embed_model.encode(query, normalize_embeddings=True)

    similarities = embeddings @ embedded_query
    indexes = np.argsort(similarities)[::-1][:k]

    search_results = [(texts[i], float(similarities[i])) for i in indexes]

    return search_results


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