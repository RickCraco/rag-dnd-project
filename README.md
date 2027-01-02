# RAG D&D Assistant

An assistant that answers questions about Dungeons & Dragons rules in Italian, using the text of the rules instead of the model's memory.

Language models often get the details of a rule wrong while sounding confident. This project uses **RAG** (*Retrieval-Augmented Generation*): it first finds the rule texts most relevant to the question, then asks the model to answer using only those texts and to cite them.

Everything runs locally on the CPU, with open models and no API keys.

> **Status: MVP0.** The full flow works from question to answer, on the 319 spells of the SRD 5.1. See [Current limitations](#current-limitations).

## How it works

```
Ingestion (once):   SRD PDF ──► 319 spells ──► embeddings ──► PostgreSQL + pgvector
                                                                       │
Every question:     question ──► embedding ──► 3 most similar texts ◄──┘
                                                        │
                                                        └──► prompt ──► LLM ──► answer
```

1. **Ingestion:** the text is extracted from the SRD PDF, cleaned and split into one text per spell. Each spell is turned into an embedding, a vector that represents its meaning. Texts and embeddings are saved in PostgreSQL, so this step runs only once.
2. **Retrieval:** the question is embedded with the same model, and the database returns the 3 most similar spells, using the pgvector extension.
3. **Generation:** the LLM receives the question and the 3 texts, and writes the answer.

| Role | Model |
|---|---|
| Embeddings | `BAAI/bge-m3`, which matches Italian questions with English texts |
| LLM | `Qwen/Qwen3-4B` |

## Getting started

You need:

- [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/), which also installs the right Python version
- [Docker](https://docs.docker.com/get-started/get-docker/) with Docker Compose, running, for the database
- about 11 GB of free RAM for the two models (developed on a 16 GB laptop)
- about 12 GB of free disk space for models and libraries

```bash
git clone https://github.com/RickCraco/rag-dnd-project.git
cd rag-dnd-project
cp .env.example .env
```

Open `.env` and choose your own password. Then start the database and download the SRD:

```bash
docker compose up -d
mkdir data
curl -L -o data/srd_5.1.pdf https://media.wizards.com/2023/downloads/dnd/SRD_CC_v5.1.pdf
```

On Windows PowerShell, use `curl.exe` instead of `curl`.

Save the spells in the database. This is needed only once, and again if the texts or the embedding model change:

```bash
uv run python -m rag_dnd_project.ingestion.indexing
```

Finally, run the demo:

```bash
uv run rag-dnd-project
```

The first time, these two commands also download the libraries and about 10 GB of models. On an Intel i7-11800H the ingestion takes more than 5 minutes, and each answer takes a few minutes.

`docker compose down` stops the database and keeps the data. Adding `-v` deletes the data too, and the ingestion has to be run again.

## Example

The command runs a fixed demo: it shows the retrieval results for four questions, then the full answer to the first one.

```
Quanti danni fa una palla di fuoco?
  0.574  Fireball
  0.572  Delayed Blast Fireball
  0.554  Produce Flame

...

Quindi, la risposta è:
- **Fireball (3° livello)**: **8d6** danni.
- **Delayed Blast Fireball (7° livello)**: **12d6** danni di base, con aumento ogni turno.
- **Produce Flame**: Non è una palla di fuoco, ma causa **1d8** danni quando lanciata.
```

The numbers are similarity scores: the higher the score, the closer the text is to the question. The question is in Italian and the spell text is in English, and the right spell still comes first. Only the last part of the answer is shown.

The damage values are correct. The answer also shows what still needs work: it talks about all three spells when only one was asked for, and it leaves out the half damage on a successful save.

## Retrieval quality

Retrieval is measured on 20 questions in Italian, each paired with the spells needed to answer it. A question counts as a success when **all** of its spells are in the top 3 results (hit rate@3).

| Embedding model | Hit rate@3 |
|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | 50% |
| `multilingual-e5-small` | 50% |
| **`bge-m3`** (current) | **85%** |

## Project structure

```
src/rag_dnd_project/
├── config.py                     # settings read from the .env file
├── database.py                   # chunks table and database connection
├── embeddings.py                 # embedding model, shared by ingestion and retrieval
├── ingestion/srd_pdf.py          # extracts and cleans the text of the SRD PDF
├── ingestion/chunking.py         # splits the text into one chunk per spell
├── ingestion/indexing.py         # runs the ingestion and saves the chunks in the database
├── ingestion/corpus.py           # 6 spells copied by hand, from the first version
├── evaluation/questions.py       # questions with the expected spells
├── evaluation/metrics.py         # hit rate of the retrieval
├── retrieval/vector_search.py    # finds the texts most similar to a question
├── generation/llm.py             # prompt, LLM loading and answer generation
└── pipeline.py                   # connects the parts and runs the demo
```

## Current limitations

- It only knows the spells of the SRD 5.1, not the monsters, items or general rules.
- The questions are written in the code: there is no way to type your own yet.
- Answers are slow, because the LLM runs on the CPU.
- Retrieval is measured on 20 questions only, and the quality of the answers is still checked by hand.

Next steps: the full SRD 5.1 instead of the spells only, automated tests, and an evaluation of the answers.

## License and attribution

This work includes material taken from the System Reference Document 5.1 ("SRD 5.1") by Wizards of the Coast LLC and available at https://dnd.wizards.com/resources/systems-reference-document. The SRD 5.1 is licensed under the Creative Commons Attribution 4.0 International License available at https://creativecommons.org/licenses/by/4.0/legalcode.
