# RAG D&D Assistant

An assistant that answers questions about Dungeons & Dragons rules in Italian, using the text of the rules instead of the model's memory.

Language models often get the details of a rule wrong while sounding confident. This project uses **RAG** (*Retrieval-Augmented Generation*): it first finds the rule texts most relevant to the question, then asks the model to answer using only those texts and to cite them.

Everything runs locally on the CPU, with open models and no API keys.

> **Status: MVP0.** The full flow works from question to answer, on a small sample of 6 spells. See [Current limitations](#current-limitations).

## How it works

```
spell texts ──► embeddings ──┐
                             ├──► 3 most similar texts ──► prompt ──► LLM ──► answer
question ─────► embedding ───┘
```

1. **Ingestion:** each spell is turned into an embedding, a vector that represents its meaning.
2. **Retrieval:** the question is embedded with the same model, and the 3 most similar spells are selected.
3. **Generation:** the LLM receives the question and the 3 texts, and writes the answer.

| Role | Model |
|---|---|
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2`, which matches Italian questions with English texts |
| LLM | `Qwen/Qwen3-4B` |

## Getting started

You need:

- [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/), which also installs the right Python version
- about 8 GB of free RAM for the LLM (developed on a 16 GB laptop)
- about 10 GB of free disk space for models and libraries

```bash
git clone https://github.com/RickCraco/rag-dnd-project.git
cd rag-dnd-project
uv run rag-dnd-project
```

The first run downloads the libraries and about 8 GB of models. After that, a run takes about 3 minutes on an Intel i7-11800H.

## Example

The command runs a fixed demo: it shows the retrieval results for four questions, then the full answer to the first one.

```
Quanti danni fa una palla di fuoco?
  0.521  Fireball
  0.483  Fire Bolt
  0.393  Cure Wounds

...

Una palla di fuoco (Fireball) fa **8d6 danni di fuoco** su un bersaglio che fallisce
il salvaguardia. Questa informazione è presente nell'ESTRATTO 1.
```

The numbers are similarity scores: the higher the score, the closer the text is to the question. The question is in Italian and the spell text is in English, and the right spell still comes first.

The damage and the citation are correct. The answer also shows what still needs work: it leaves out the half damage on a successful save, and "salvaguardia" is not the Italian term for a saving throw ("tiro salvezza").

## Project structure

```
src/rag_dnd_project/
├── embeddings.py                 # embedding model, shared by ingestion and retrieval
├── ingestion/corpus.py           # the spell texts
├── retrieval/vector_search.py    # finds the texts most similar to a question
├── generation/llm.py             # prompt, LLM loading and answer generation
└── pipeline.py                   # connects the parts and runs the demo
```

## Current limitations

- It only knows 6 spells: Fireball, Fire Bolt, Cure Wounds, Healing Word, Magic Missile and Shield.
- The questions are written in the code: there is no way to type your own yet.
- Embeddings are kept in memory and recomputed at every run.
- Answers are slow, because the LLM runs on the CPU.
- Quality has only been checked by hand on four questions.

Next steps: the full rules document with automatic chunking, persistent storage for the embeddings, and an evaluation set to measure answer quality.

## License and attribution

This work includes material taken from the System Reference Document 5.1 ("SRD 5.1") by Wizards of the Coast LLC and available at https://dnd.wizards.com/resources/systems-reference-document. The SRD 5.1 is licensed under the Creative Commons Attribution 4.0 International License available at https://creativecommons.org/licenses/by/4.0/legalcode.
