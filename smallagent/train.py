"""Trace encoding with assistant-only labels, and the training schedule and checkpoints."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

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


def schedule(n_rows: int, epochs: int, accumulation: int, seed: int) -> list[list[int]]:
    """Row indices of every optimizer step; one seeded shuffle per epoch, short last group kept."""
    rng, steps = random.Random(seed), []
    for _ in range(epochs):
        order = list(range(n_rows))
        rng.shuffle(order)
        steps += [order[i:i + accumulation] for i in range(0, n_rows, accumulation)]
    return steps


def exposure(rows: list[dict], steps: list[list[int]]) -> dict:
    """Training exposure after these optimizer steps; repeated visits count each time."""
    seen = [i for step in steps for i in step]
    return {"unique_rows": len(set(seen)), "optimizer_steps": len(steps), "examples_seen": len(seen),
            "nonpadding_tokens_seen": sum(len(rows[i]["input_ids"]) for i in seen),
            "supervised_tokens_seen": sum(sum(t != IGNORE for t in rows[i]["labels"]) for i in seen)}


def lr_scale(step: int, warmup: int, total: int) -> float:
    """Learning-rate factor of zero-based optimizer step: linear warmup, then cosine to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def latest_checkpoint(root: Path, input_hash: str) -> tuple[Path, int] | None:
    """Newest complete checkpoint and its step; directories without complete.json are ignored."""
    found = []
    for marker in root.glob("step-*/complete.json"):
        info = json.loads(marker.read_text())
        found.append((info["step"], marker.parent, info["input_hash"]))
    if not found:
        return None
    step, path, saved = max(found, key=lambda f: f[0])
    if saved != input_hash:
        raise ValueError(f"{path} was trained on other data or another schedule; not resuming")
    return path, step
