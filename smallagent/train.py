"""Trace encoding with assistant-only labels (QLoRA fitting is added in Task 6)."""
from __future__ import annotations

from smallagent.models import to_template_messages

IGNORE = -100


def _assistant_spans(messages: list[dict], tools, tokenizer) -> tuple[str, list[tuple[int, int]]] | None:
    """Rendered text and the character span of each assistant payload with its end-of-turn token."""
    def render(part, prompt=False):
        return tokenizer.apply_chat_template(part, tools=tools or None, tokenize=False, add_generation_prompt=prompt)

    messages = to_template_messages(messages)
    full = render(messages)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        head, upto = render(messages[:i], prompt=True), render(messages[:i + 1])
        if not (upto.startswith(head) and full.startswith(upto)):
            return None
        spans.append((len(head), len(upto.rstrip("\n"))))
    return full, spans


def encode_trace(row: dict, tokenizer, max_tokens: int = 4096) -> dict | None:
    """Token IDs with labels only on assistant payloads, their calls and end-of-turn tokens.

    None if the whole example exceeds max_tokens or a token straddles a payload boundary.
    """
    rendered = _assistant_spans(row["messages"], row["tools"], tokenizer)
    if rendered is None or not rendered[1]:
        return None
    text, spans = rendered
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    if len(ids) > max_tokens:
        return None
    labels = []
    for token, (a, b) in zip(ids, enc["offset_mapping"]):
        hit = next(((s, e) for s, e in spans if a < e and b > s), None)
        if hit is None:
            labels.append(IGNORE)
        elif hit[0] <= a and b <= hit[1]:
            labels.append(token)
        else:
            return None
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def pad_batch(examples: list[dict], pad_id: int) -> dict:
    """Right-pad to the longest example; padding has attention 0 and label -100."""
    width = max(len(e["input_ids"]) for e in examples)
    fill = {"input_ids": pad_id, "attention_mask": 0, "labels": IGNORE}
    return {k: [e[k] + [v] * (width - len(e[k])) for e in examples] for k, v in fill.items()}
