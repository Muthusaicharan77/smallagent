"""Training data: ToolACE normalisation and selection.

ToolACE text is inert data. Calls are parsed with `ast` and accepted only when every argument is
a literal; nothing from the dataset is ever evaluated or executed.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter

TOOLACE_SYSTEM = "You are a helpful assistant. Use the available tools when they are needed."
RANK_SEED = 31
_TOOLS_MARKER = "Here is a list of functions in JSON format that you can invoke:"
_ENGLISH = re.compile(r"\b(the|you|your|please|can)\b")
_MEDIA = re.compile(r"data:[a-z]+/[a-z0-9.+-]+;base64,|[A-Za-z0-9+/]{400,}")
_TYPES = {"dict": "object", "object": "object", "str": "string", "string": "string", "int": "integer",
          "integer": "integer", "float": "number", "number": "number", "double": "number",
          "bool": "boolean", "boolean": "boolean", "list": "array", "array": "array", "tuple": "array"}
_PY = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": (list, tuple), "object": dict}


class Reject(Exception):
    """A row that fails a filter; the message is the recorded reason."""


def _function_name(name) -> str:
    if not isinstance(name, str):
        raise Reject("bad_schema")
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
    if not clean or len(clean) > 64:
        raise Reject("bad_function_name")
    return clean


def _schema(node):
    """JSON-schema copy with ToolACE's Python type names mapped to JSON types."""
    if not isinstance(node, dict):
        raise Reject("bad_schema")
    out = {}
    for key, value in node.items():
        if key == "type":
            if isinstance(value, str) and value in _TYPES:
                out["type"] = _TYPES[value]
            elif value != "any":
                raise Reject("bad_schema")
        elif key == "properties":
            if not isinstance(value, dict):
                raise Reject("bad_schema")
            out[key] = {k: _schema(v) for k, v in value.items()}
        elif key == "items" and isinstance(value, dict):
            out[key] = _schema(value)
        elif value is not None:
            out[key] = value
    return out


def _tools(system: str) -> tuple[dict[str, dict], list[dict]]:
    """Original name -> normalised function, plus the OpenAI tool list."""
    _, found, rest = system.partition(_TOOLS_MARKER)
    if not found:
        raise Reject("no_tool_list")
    try:
        raw, _ = json.JSONDecoder().raw_decode(rest.lstrip())
    except ValueError:
        raise Reject("bad_tool_json") from None
    if not isinstance(raw, list) or not raw:
        raise Reject("bad_tool_json")
    by_name, seen = {}, set()
    for tool in raw:
        if not isinstance(tool, dict):
            raise Reject("bad_schema")
        name = _function_name(tool.get("name"))
        if name.lower() in seen:
            raise Reject("name_collision")
        seen.add(name.lower())
        params = _schema(tool.get("parameters") or {"type": "dict", "properties": {}})
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        required = params.get("required", [])
        if params["type"] != "object" or not isinstance(required, list) \
                or not all(isinstance(r, str) for r in required) or not set(required) <= set(params["properties"]):
            raise Reject("bad_schema")
        by_name[tool["name"]] = {"name": name, "description": str(tool.get("description") or ""), "parameters": params}
    return by_name, [{"type": "function", "function": f} for f in by_name.values()]


def _call(text: str, tools: dict[str, dict]) -> tuple[str, dict]:
    """Parse `[Tool Name(key=literal, ...)]` into (original tool name, arguments)."""
    text = text.strip()
    if not (text.startswith("[") and text.endswith(")]")):
        raise Reject("no_single_call")
    body = text[1:-1]
    name = max((n for n in tools if body.startswith(n + "(")), key=len, default=None)
    if name is None:
        raise Reject("unknown_tool")
    try:
        node = ast.parse("f" + body[len(name):], mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise Reject("unparsable_call") from None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
        raise Reject("no_single_call")
    keys = [k.arg for k in node.keywords]
    if node.args or None in keys:
        raise Reject("positional_argument")
    if len(set(keys)) != len(keys):
        raise Reject("duplicate_argument")
    try:
        args = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
        args = json.loads(json.dumps(args, allow_nan=False))
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
        raise Reject("non_literal_argument") from None
    params = tools[name]["parameters"]
    if not set(args) <= set(params["properties"]):
        raise Reject("unknown_argument")
    if not set(params.get("required", [])) <= set(args):
        raise Reject("missing_required")
    for key, value in args.items():
        kind = params["properties"][key].get("type")
        if kind and (not isinstance(value, _PY[kind]) or (isinstance(value, bool) and kind in ("integer", "number"))):
            raise Reject("argument_type")
    return name, args


def _parse(row: dict) -> dict:
    by_name, tools = _tools(row["system"])
    roles = {"user": "user", "assistant": "assistant", "tool": "tool"}
    turns = [(roles.get(m["from"]), m["value"]) for m in row["conversations"]]
    if any(r is None or not isinstance(v, str) for r, v in turns):
        raise Reject("bad_role")
    at = next((i for i, (r, _) in enumerate(turns) if r == "tool"), None)
    if at is None or at < 2 or at + 1 >= len(turns):
        raise Reject("no_tool_episode")
    turns = turns[:at + 2]  # up to the first answer after the first tool result
    if [r for r, _ in turns] != ["user", "assistant"] * (at // 2) + ["tool", "assistant"]:
        raise Reject("role_order")
    name, args = _call(turns[at - 1][1], by_name)
    try:
        results = json.loads(turns[at][1])
    except ValueError:
        raise Reject("truncated_result") from None
    if not (isinstance(results, list) and len(results) == 1 and isinstance(results[0], dict)
            and results[0].get("name") == name and "results" in results[0]):
        raise Reject("result_mismatch")
    if any(_MEDIA.search(v) for _, v in turns):
        raise Reject("inline_media")
    if any(not v.strip() for _, v in turns):
        raise Reject("empty_message")
    if not all(_ENGLISH.search(v.casefold()) for v in (turns[0][1], turns[-1][1])):
        raise Reject("not_english")
    messages = [{"role": "system", "content": TOOLACE_SYSTEM}]
    messages += [{"role": r, "content": v.strip()} for r, v in turns]
    messages[at] = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {
        "name": by_name[name]["name"], "arguments": json.dumps(args, ensure_ascii=False)}}]}
    messages[at + 1] = {"role": "tool", "tool_call_id": "call_0",
                        "content": json.dumps(results[0]["results"], ensure_ascii=False)}
    return {"id": None, "source": "toolace", "domain": "general", "split": None, "messages": messages,
            "tools": tools, "initial_hash": None, "final_hash": None, "checks": {}}


def parse_toolace(row: dict) -> tuple[dict | None, str | None]:
    """(trace row, None) or (None, rejection reason)."""
    try:
        return _parse(row), None
    except Reject as e:
        return None, str(e)


def normalize_toolace(row: dict) -> dict | None:
    return parse_toolace(row)[0]


def content_hash(row: dict) -> str:
    """Hash of case- and whitespace-normalised messages and tools."""
    text = json.dumps([row["messages"], row["tools"]], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def select_toolace(rows: list[dict], holdout: int = 24, train: int = 2000, encodable=None,
                   benchmark_ids: frozenset[str] | set[str] = frozenset()) -> tuple[list[dict], dict]:
    """Rank rows by SHA-256 of "31:<index>", filter, deduplicate and split.

    encodable(row) -> bool applies the token cap; benchmark_ids are strings (entity IDs,
    normalised scenarios) whose presence in a conversation rejects the row.
    """
    ids = [b.casefold() for b in benchmark_ids]
    order = sorted(range(len(rows)), key=lambda i: (hashlib.sha256(f"{RANK_SEED}:{i}".encode()).hexdigest(), i))
    reasons: Counter = Counter()
    seen, eligible = set(), []
    for i in order:
        r, reason = parse_toolace(rows[i])
        if r is not None:
            text = json.dumps(r["messages"], ensure_ascii=False).casefold()
            if any(b in text for b in ids):
                reason = "benchmark_match"
            elif encodable is not None and not encodable(r):
                reason = "not_encodable"
            elif (h := content_hash(r)) in seen:
                reason = "duplicate"
        if reason:
            reasons[reason] += 1
            continue
        seen.add(h)
        r["id"] = f"toolace-{i}"
        eligible.append(r)
    counts = {"rows": len(rows), "eligible": len(eligible), "holdout": holdout, "train": train,
              "reasons": dict(reasons.most_common())}
    if len(eligible) < holdout + train:
        raise ValueError(f"only {len(eligible)} eligible rows, need {holdout + train}: {counts}")
    picked = eligible[:holdout + train]
    for n, r in enumerate(picked):
        r["split"] = "holdout" if n < holdout else "train"
    return picked, counts
