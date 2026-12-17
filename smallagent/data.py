"""Training data: ToolACE normalisation and selection.

ToolACE text is inert data. Calls are parsed with `ast` and accepted only when every argument is
a literal; nothing from the dataset is ever evaluated or executed.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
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
    if at is None:
        turns, at, kind = turns[:2], 2, "call_only"  # request and call, no result to answer from
        shape = ["user", "assistant"]
    else:
        turns, kind = turns[:at + 2], "complete"  # up to the first answer after the first result
        shape = ["user", "assistant"] * (at // 2) + ["tool", "assistant"]
    if [r for r, _ in turns] != shape:
        raise Reject("role_order")
    name, args = _call(turns[at - 1][1], by_name)
    if kind == "complete":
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
    if kind == "complete" and re.fullmatch(r"\[.*\)\s*\]", turns[-1][1].strip(), re.S):
        raise Reject("followup_call_as_text")
    prose = [turns[0][1]] + ([turns[-1][1]] if kind == "complete" else [])
    if not all(_ENGLISH.search(v.casefold()) for v in prose):
        raise Reject("not_english")
    messages = [{"role": "system", "content": TOOLACE_SYSTEM}]
    messages += [{"role": r, "content": v.strip()} for r, v in turns]
    messages[at] = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {
        "name": by_name[name]["name"], "arguments": json.dumps(args, ensure_ascii=False)}}]}
    if kind == "complete":
        messages[at + 1] = {"role": "tool", "tool_call_id": "call_0",
                            "content": json.dumps(results[0]["results"], ensure_ascii=False)}
    return {"id": None, "source": "toolace", "domain": "general", "split": None, "messages": messages,
            "tools": tools, "initial_hash": None, "final_hash": None, "checks": {"kind": kind}}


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

    The holdout uses complete episodes only. Training takes the remaining complete episodes,
    then call-only rows, each in rank order.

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
    complete = [r for r in eligible if r["checks"]["kind"] == "complete"]
    call_only = [r for r in eligible if r["checks"]["kind"] == "call_only"]
    held = complete[:holdout]
    fit = (complete[holdout:] + call_only)[:train]
    counts = {"rows": len(rows), "eligible": len(eligible), "holdout": len(held), "train": len(fit),
              "eligible_by_kind": {"complete": len(complete), "call_only": len(call_only)},
              "train_by_kind": {k: sum(r["checks"]["kind"] == k for r in fit) for k in ("complete", "call_only")},
              "reasons": dict(reasons.most_common())}
    if len(held) < holdout or len(fit) < train:
        raise ValueError(f"not enough eligible rows for {holdout} holdout + {train} training: {counts}")
    for r in held:
        r["split"] = "holdout"
    for r in fit:
        r["split"] = "train"
    return held + fit, counts


def _stream_state(attempts: list[dict], seeds) -> dict[int, tuple[bool, set]]:
    """index -> (accepted, trace seeds already tried) for one domain and split."""
    state: dict[int, tuple[bool, set]] = {}
    for a in attempts:
        ok, tried = state.get(a["index"], (False, set()))
        state[a["index"]] = (ok or a["accepted"], tried | {a["trace_seed"]})
    return state


def next_attempt(attempts: list[dict], plan: dict, seeds, running=frozenset()) -> tuple | None:
    """Next (domain, split, index, trace seed): least-served stream first, one attempt per task at a time.

    A stream ends when accepted plus running tasks reach its target or its candidate ceiling is used.
    """
    best = None
    for domain, splits in plan.items():
        for split, limit in splits.items():
            mine = [a for a in attempts if (a["domain"], a["split"]) == (domain, split)]
            busy = {i for d, s, i in running if (d, s) == (domain, split)}
            state = _stream_state(mine, seeds)
            accepted = sum(ok for ok, _ in state.values())
            if limit["target"] is not None and accepted + len(busy) >= limit["target"]:
                continue
            for i in range(limit["ceiling"]):
                ok, tried = state.get(i, (False, set()))
                left = [s for s in seeds if s not in tried]
                if i in busy or ok or not left:
                    continue
                served = len(mine) + len(busy)
                if best is None or served < best[0]:
                    best = (served, (domain, split, i, left[0]))
                break
    return best[1] if best else None


def summarize_attempts(attempts: list[dict], seeds) -> dict:
    """Per domain and split: attempts, finished candidates, acceptances, yield, reasons and time."""
    out: dict = {}
    for domain, split in dict.fromkeys((a["domain"], a["split"]) for a in attempts):
        mine = [a for a in attempts if (a["domain"], a["split"]) == (domain, split)]
        done = {i for i, (ok, tried) in _stream_state(mine, seeds).items() if ok or tried >= set(seeds)}
        accepted = sum(a["accepted"] for a in mine)
        wall = sum(a["wall_s"] for a in mine if a["index"] in done)
        out.setdefault(domain, {})[split] = {
            "attempts": len(mine), "finished": len(done), "accepted": accepted,
            "yield": round(accepted / len(done), 4) if done else None,
            "wall_s_per_candidate": round(wall / len(done), 2) if done else None,
            "reasons": dict(Counter(a["reason"] for a in mine if not a["accepted"]).most_common())}
    return out


def size_plan(pilot: dict, spent_hours: float, budget_hours: float, parallel: float = 1.0, target: int = 90,
              minimum: int = 70, holdout: int = 8, floor: float = 0.40, gpus: int = 1) -> dict:
    """Candidate ceilings per domain from the pilot, projected GPU-hours and reasons to stop.

    parallel is the measured episode-time divided by session time (1 for single-stream). Every
    GPU reserved for the session counts: an hour on two T4s is two GPU-hours.
    """
    plan, stop, rest = {}, [], 0.0
    for domain, s in pilot.items():
        t, h = s["train"], s["holdout"]
        y = t["yield"]
        if y < floor:
            stop.append(f"{domain}: training yield {y:.2f} is below {floor:.2f}")
            continue
        pooled = (t["accepted"] + h["accepted"]) / (t["finished"] + h["finished"])
        plan[domain] = {"train": {"target": target, "ceiling": min(180, max(100, math.ceil(target / y - 1e-9)))},
                        "holdout": {"target": holdout, "ceiling": min(40, max(20, math.ceil(holdout / pooled - 1e-9)))}}
        need = math.ceil(max(0, minimum - t["accepted"]) / y - 1e-9)
        need_h = math.ceil(max(0, holdout - h["accepted"]) / pooled - 1e-9)
        rest += (need * t["wall_s_per_candidate"] + need_h * h["wall_s_per_candidate"]) * gpus / parallel / 3600
    projected = spent_hours + rest * 1.2
    if projected > budget_hours:
        stop.append(f"projected {projected:.1f} GPU-hours to the minimum exceeds the budget of {budget_hours}")
    return {"plan": plan, "projected_hours_minimum": round(projected, 4), "stop": stop}


def write_jsonl(path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def mix_rows(teacher: list[dict], toolace: list[dict]) -> list[dict]:
    """Mixed training rows: every teacher training trace, then every ToolACE training row."""
    rows = [r for r in teacher + toolace if r["split"] == "train"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate training row id")
    return rows


def build_mixed(out_dir) -> dict:
    """Write mixed.jsonl from teacher.jsonl and toolace.jsonl."""
    teacher, toolace = read_jsonl(out_dir / "teacher.jsonl"), read_jsonl(out_dir / "toolace.jsonl")
    rows = mix_rows(teacher, toolace)
    write_jsonl(out_dir / "mixed.jsonl", rows)
    counts = {s: sum(r["source"] == s for r in rows) for s in ("teacher", "toolace")}
    print(json.dumps({"mixed": counts}, indent=2))
    return counts


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_toolace(study: dict, out_dir) -> dict:
    """Select ToolACE rows with the student tokenizer; writes toolace.jsonl and counts.json."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from smallagent.bench import benchmark_fingerprints
    from smallagent.paths import write_json
    from smallagent.train import encode_trace

    rev, cfg = study["revisions"], study["data"]
    src = hf_hub_download(rev["toolace"]["repo"], "data.json", revision=rev["toolace"]["rev"], repo_type="dataset")
    with open(src, encoding="utf-8") as f:
        raw = json.load(f)
    tok = AutoTokenizer.from_pretrained(rev["student"]["repo"], revision=rev["student"]["rev"])
    cap = study["caps"]["train_tokens"]
    picked, counts = select_toolace(raw, cfg["toolace_holdout"], cfg["toolace_train"],
                                    encodable=lambda r: encode_trace(r, tok, cap) is not None,
                                    benchmark_ids=benchmark_fingerprints())
    lengths = sorted(len(encode_trace(r, tok, cap)["input_ids"]) for r in picked)
    counts.update(revision=rev["toolace"]["rev"], max_tokens=cap, total_tokens=sum(lengths),
                  p50_tokens=lengths[len(lengths) // 2], p95_tokens=lengths[int(len(lengths) * 0.95)])
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "toolace.jsonl", picked)
    path = out_dir / "counts.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged["toolace"] = counts
    write_json(path, merged)
    print(json.dumps(counts, indent=2))
    for r in picked[:10]:
        print(json.dumps({"id": r["id"], "split": r["split"], "messages": r["messages"]}, ensure_ascii=False)[:1500])
    return counts
