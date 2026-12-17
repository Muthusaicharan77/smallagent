"""Qwen3 output parsing and message conversion for the local chat-completions server.

Pure functions only: the Pi tests import this module without torch or the benchmark.
"""
from __future__ import annotations

import json
import re
import uuid

_THINK = re.compile(r"<think>.*?</think>", re.S)
_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def parse_qwen_output(text: str) -> dict:
    """Split a Qwen3 completion into text content and OpenAI-style tool calls.

    Any call with broken JSON, a missing name or non-object arguments rejects the whole batch:
    tool_calls is empty and error is "bad_arguments", so no tool runs on a partial batch.
    """
    text = _THINK.sub("", text)
    if "<think>" in text:  # unterminated reasoning block: drop it
        text = text.split("<think>", 1)[0]
    raw_calls = _CALL.findall(text)
    content = _CALL.sub("", text)
    if "<tool_call>" in content:  # an unterminated call is a broken call
        content = content.split("<tool_call>", 1)[0]
        raw_calls.append("")
    content = content.strip()
    calls, error = [], None
    for raw in raw_calls:
        try:
            obj = json.loads(raw.strip())
        except json.JSONDecodeError:
            error = "bad_arguments"
            break
        args = obj.get("arguments", {}) if isinstance(obj, dict) else None
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(args, dict):
            error = "bad_arguments"
            break
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": obj["name"], "arguments": json.dumps(args, ensure_ascii=False)}})
    if error:
        calls = []
    return {"content": content, "tool_calls": calls, "error": error}


def to_template_messages(messages: list[dict]) -> list[dict]:
    """OpenAI chat messages -> the shape Qwen's chat template renders (arguments as objects)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict(c.get("function") or {"name": c.get("name"), "arguments": c.get("arguments")})
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                calls.append({"id": c.get("id"), "type": "function", "function": fn})
            m["tool_calls"] = calls
        else:
            m.pop("tool_calls", None)
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def fits_context(prompt_tokens: int, max_new_tokens: int, cap: int) -> bool:
    """True if prompt plus the generation budget stays within the inference token cap."""
    return prompt_tokens + max_new_tokens <= cap


def chat_response(model: str, parsed: dict, prompt_tokens: int, completion_tokens: int,
                  hit_length: bool, raw_text: str | None = None, extra: dict | None = None) -> dict:
    """OpenAI chat.completion body for one parsed Qwen output.

    A rejected call batch (error set) is answered as plain text with HTTP 200, so the client
    never retries it and no tool runs; the error is reported in the "smallagent" field.
    """
    calls = parsed["tool_calls"] or None
    content = parsed["content"]
    if not calls and not content:
        content = (raw_text or "").strip() or "..."
    finish = "length" if hit_length else ("tool_calls" if calls else "stop")
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
        "smallagent": {"error": parsed["error"], **(extra or {})},
    }
