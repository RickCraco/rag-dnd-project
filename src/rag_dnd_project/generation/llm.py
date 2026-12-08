"""Load the LLM, build the RAG prompt and generate an answer."""

from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase


LLM_NAME = "Qwen/Qwen3-4B"

SYSTEM_PROMPT = """Sei un assistente di Dungeons & Dragons, segui le seguenti regole:

1. Rispondi usando solo le informazioni presenti negli ESTRATTI forniti.
2. Se gli ESTRATTI NON contengono la risposta dillo esplicitamente, ma riporta ugualmente le informazioni pertinenti che contengono con il loro numero.
3. Indica il numero dell'ESTRATTO da cui prendi l'informazione.
4. Rispondi sempre in italiano."""


def load_llm_model() -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    llm = AutoModelForCausalLM.from_pretrained(LLM_NAME)

    return llm, tokenizer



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