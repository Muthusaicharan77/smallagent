"""Loopback OpenAI-compatible chat-completions server for a local Qwen model (NF4, FP16 compute).

    .gpu/bin/python -m smallagent.serve --repo Qwen/Qwen3-14B --rev <sha> --device 1 --port 8002 \
        [--adapter out/adapters/mixed] [--batch-window-ms 50] [--calls out/calls/sim.jsonl]

One model per process and one GPU per model. Requests are generated one at a time, except that
with --batch-window-ms > 0 greedy requests arriving within the window are grouped into one
left-padded generate call. Sampled requests (temperature > 0, the simulated user) always run
alone, seeded with the request's seed. Each call is appended to the --calls JSONL with its tag.
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from concurrent.futures import Future

from smallagent import attention
from smallagent.models import chat_response, fits_context, parse_qwen_output, to_template_messages

GEN_CAP = 384
CONTEXT_CAP = 16384
MAX_BATCH = 8
_STOP = object()


class Batcher:
    """Serialises generation; groups greedy requests that arrive within window_ms.

    generate_fn(batch) takes a list of (input_ids, params) and returns one result per item.
    """

    def __init__(self, generate_fn, window_ms: int = 0, max_batch: int = MAX_BATCH):
        self._fn = generate_fn
        self._window = window_ms / 1000.0
        self._max = max_batch
        self._q: queue.Queue = queue.Queue()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    @staticmethod
    def _greedy(params: dict) -> bool:
        return not params.get("temperature")

    def submit(self, input_ids, params: dict):
        fut: Future = Future()
        self._q.put((input_ids, params, fut))
        return fut.result()

    def close(self) -> None:
        self._q.put(_STOP)
        self._worker.join()

    def _run(self, items) -> None:
        try:
            outs = self._fn([(ids, p) for ids, p, _ in items])
            for (_, _, fut), out in zip(items, outs):
                fut.set_result(out)
        except Exception as e:  # every waiting client sees the failure
            for _, _, fut in items:
                if not fut.done():
                    fut.set_exception(e)

    def _loop(self) -> None:
        carry = None  # an item taken from the queue that could not join the last batch
        while True:
            item, carry = (carry if carry is not None else self._q.get()), None
            if item is _STOP:
                return
            batch = [item]
            if self._window > 0 and self._greedy(item[1]):
                deadline = time.monotonic() + self._window
                while len(batch) < self._max:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    try:
                        nxt = self._q.get(timeout=left)
                    except queue.Empty:
                        break
                    if nxt is _STOP or not self._greedy(nxt[1]):
                        carry = nxt
                        break
                    batch.append(nxt)
            self._run(batch)


def pick_slot(slots: list[list[int]], ids: list[int], minimum: int) -> tuple[int | None, int]:
    """(slot index, reusable tokens) of the cached sequence sharing the longest prefix with ids."""
    best, length = None, 0
    for i, cached in enumerate(slots):
        n, limit = 0, min(len(cached), len(ids) - 1)
        while n < limit and cached[n] == ids[n]:
            n += 1
        if n > length:
            best, length = i, n
    return (best, length) if length >= minimum else (None, 0)


def use_efficient_attention() -> None:
    """Keep SDPA on the memory-efficient kernel on GPUs without flash attention (T4).

    Without a padding mask, transformers hands Qwen's grouped key/value heads to SDPA unexpanded.
    The memory-efficient kernel rejects that shape, and PyTorch falls back to the math kernel,
    which materialises the full attention matrix (3.5 GiB per layer at 4,900 tokens for the 14B).
    Expanding the heads avoids it; disabling the math kernel turns any new fallback into an error.
    """
    import torch
    from transformers.integrations import sdpa_attention

    if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
        raise RuntimeError("transformers changed its SDPA integration; recheck use_efficient_attention")
    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
    torch.backends.cuda.enable_math_sdp(False)
    attention.install()


def render_prompt(tok, messages: list[dict], tools: list[dict] | None) -> list[int]:
    text = tok.apply_chat_template(to_template_messages(messages), tools=tools or None,
                                   add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


class Generator:
    """A Qwen model in NF4 with FP16 compute and SDPA attention on one GPU."""

    def __init__(self, repo: str, rev: str, device: int, adapter: str | None = None, prefix_slots: int = 0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        use_efficient_attention()
        self.torch = torch
        self.device = device
        self.prefix_slots = prefix_slots  # conversations whose key/value cache is kept
        self._slots: list[tuple[list[int], object]] = []
        self.tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(
            repo, revision=rev, quantization_config=quant, dtype=torch.float16,
            attn_implementation="sdpa", device_map={"": device}, low_cpu_mem_usage=True)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def render(self, messages: list[dict], tools: list[dict] | None) -> list[int]:
        return render_prompt(self.tok, messages, tools)

    def generate(self, batch: list[tuple[list[int], dict]]) -> list[dict]:
        torch = self.torch
        max_new = max(p["max_tokens"] for _, p in batch)
        first = batch[0][1]
        kwargs = dict(max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id)
        if self._sampled(first):
            assert len(batch) == 1, "sampled requests run alone"
            seed = int(first.get("seed") or 0)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            kwargs.update(do_sample=True, temperature=float(first["temperature"]),
                          top_p=float(first.get("top_p") or 1.0), top_k=None)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        enc = self.tok.pad({"input_ids": [ids for ids, _ in batch]}, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        reuse = bool(self.prefix_slots and len(batch) == 1)
        reused, cache = self._take_cache(batch[0][0]) if reuse else (0, attention.buffer_cache())
        kwargs["past_key_values"] = cache
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**enc, **kwargs)
        gen_s = time.perf_counter() - t0
        if reuse:
            self._slots.append((out[0][:cache.get_seq_length()].tolist(), cache))
        width = enc["input_ids"].shape[1]
        results = []
        for row, (ids, p) in zip(out, batch):
            new = row[width:].tolist()
            cut = len(new)
            for i, t in enumerate(new):
                if t in self.eos:
                    cut = i
                    break
            hit_eos = cut < len(new)
            new = new[:min(cut, p["max_tokens"])]
            results.append({"tokens": new, "text": self.tok.decode(new, skip_special_tokens=False),
                            "prompt_tokens": len(ids), "hit_length": not hit_eos and len(new) >= p["max_tokens"],
                            "gen_s": gen_s, "batch": len(batch), "reused_tokens": reused})
        return results

    def _take_cache(self, ids: list[int]):
        """A cache holding the longest known prefix of ids, or an empty one; evicts the oldest slot."""
        i, n = pick_slot([s for s, _ in self._slots], ids, minimum=64)
        if i is not None:
            _, cache = self._slots.pop(i)
            cache.crop(n)
            return n, cache
        while len(self._slots) >= self.prefix_slots:
            self._slots.pop(0)
        return 0, attention.buffer_cache()

    @staticmethod
    def _sampled(p: dict) -> bool:
        return bool(p.get("temperature"))

    def stats(self) -> dict:
        import os

        import psutil
        torch = self.torch
        return {"device": self.device,
                "peak_vram_bytes": int(torch.cuda.max_memory_allocated(self.device)),
                "reserved_vram_bytes": int(torch.cuda.max_memory_reserved(self.device)),
                "rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss)}


def with_guidance(messages: list[dict], guidance: str | None) -> list[dict]:
    """The conversation with extra system instructions that the caller's history never contains."""
    if not guidance:
        return messages
    first = messages[0]
    return [{**first, "content": f"{first['content']}\n\n{guidance}"}] + messages[1:]


def make_app(gen: Generator, batcher: Batcher, name: str, calls_path: str | None):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    app = FastAPI()
    lock = threading.Lock()

    def log_call(row: dict) -> None:
        if calls_path:
            with lock, open(calls_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    @app.get("/health")
    def health():
        return {"ok": True, "model": name}

    @app.get("/stats")
    def stats():
        return gen.stats()

    @app.post("/v1/chat/completions")
    def completions(body: dict):
        t0 = time.perf_counter()
        max_new = min(int(body.get("max_tokens") or body.get("max_completion_tokens") or GEN_CAP), GEN_CAP)
        params = {"max_tokens": max_new, "temperature": body.get("temperature") or 0.0,
                  "top_p": body.get("top_p"), "seed": body.get("seed")}
        ids = gen.render(with_guidance(body["messages"], body.get("guidance")), body.get("tools"))
        tag, role = body.get("tag"), body.get("role")
        if not fits_context(len(ids), max_new, CONTEXT_CAP):
            log_call({"tag": tag, "role": role, "prompt_tokens": len(ids), "error": "context_cap"})
            return JSONResponse(status_code=400, content={"error": {
                "message": f"context_cap: {len(ids)} prompt + {max_new} new > {CONTEXT_CAP}",
                "type": "invalid_request_error", "code": "context_cap"}})
        out = batcher.submit(ids, params)
        parsed = parse_qwen_output(out["text"])
        new = out["completion_tokens"] if "completion_tokens" in out else len(out["tokens"])
        resp = chat_response(name, parsed, out["prompt_tokens"], new, out["hit_length"],
                             raw_text=out["text"], extra={"gen_s": out["gen_s"], "batch": out["batch"]})
        log_call({"tag": tag, "role": role, "prompt_tokens": out["prompt_tokens"],
                  "completion_tokens": new, "error": parsed["error"],
                  "finish": resp["choices"][0]["finish_reason"], "n_calls": len(parsed["tool_calls"]),
                  "gen_s": round(out["gen_s"], 3), "wall_s": round(time.perf_counter() - t0, 3),
                  "batch": out["batch"], "reused_tokens": out.get("reused_tokens", 0), "sampling": {k: params[k] for k in ("temperature", "top_p", "seed")}})
        return resp

    return app


FIXTURE_PROMPTS = [
    "I want to cancel my reservation ABC123.",
    "What is the status of order #W2378156?",
    "My phone has no mobile data since this morning.",
    "Can I change my flight to tomorrow? My user id is mia_li_3668.",
    "Please exchange the keyboard in my last order for a different color.",
    "How many checked bags can a silver member bring on basic economy?",
    "I was charged twice for the same order. Please refund one charge.",
    "Book me a one-way flight from JFK to SEA on May 20.",
]
FIXTURE_TOOL = {"type": "function", "function": {
    "name": "get_reservation_details", "description": "Get the details of a reservation.",
    "parameters": {"type": "object", "properties": {"reservation_id": {"type": "string"}},
                   "required": ["reservation_id"]}}}


def check_batched_equals_single(device: int = 0, repo: str | None = None, rev: str | None = None,
                                window_ms: int = 50, max_tokens: int = 64) -> dict:
    """Greedy outputs for 8 fixture prompts: one at a time vs 8 concurrent clients batched."""
    from smallagent.cli import load_study

    study = load_study()
    repo = repo or study["revisions"]["student"]["repo"]
    rev = rev or study["revisions"]["student"]["rev"]
    gen = Generator(repo, rev, device)
    params = {"max_tokens": max_tokens, "temperature": 0.0}
    inputs = [gen.render([{"role": "system", "content": "You are a customer service agent."},
                          {"role": "user", "content": p}], [FIXTURE_TOOL]) for p in FIXTURE_PROMPTS]
    t0 = time.perf_counter()
    single = [gen.generate([(ids, params)])[0]["tokens"] for ids in inputs]
    single_s = time.perf_counter() - t0
    b = Batcher(gen.generate, window_ms=window_ms)
    batched: list = [None] * len(inputs)
    sizes: list = [None] * len(inputs)

    def client(i):
        r = b.submit(inputs[i], params)
        batched[i], sizes[i] = r["tokens"], r["batch"]

    t0 = time.perf_counter()
    threads = [threading.Thread(target=client, args=(i,)) for i in range(len(inputs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    batched_s = time.perf_counter() - t0
    b.close()
    mismatched = [i for i in range(len(inputs)) if single[i] != batched[i]]
    result = {"identical": not mismatched, "mismatched_prompts": mismatched, "batch_sizes": sizes,
              "single_s": round(single_s, 2), "batched_s": round(batched_s, 2),
              "repo": repo, "rev": rev, "window_ms": window_ms, "max_tokens": max_tokens}
    del gen
    import gc

    import torch
    gc.collect()
    torch.cuda.empty_cache()
    return result


def check_prefix_cache(device: int = 0, turns: int = 4, max_tokens: int = 64) -> dict:
    """Greedy multi-turn dialogue with a long policy: outputs and time with and without the cache."""
    from smallagent.cli import load_study

    student = load_study()["revisions"]["student"]
    gen = Generator(student["repo"], student["rev"], device)
    policy = "\n".join(f"Rule {i}: a booking of type {i} can be changed until {i % 24}:00 for {i * 3} dollars."
                       for i in range(220))
    runs = {}
    for slots in (0, 1):
        gen.prefix_slots = slots
        messages = [{"role": "system", "content": policy}]
        texts, seconds, reused = [], 0.0, []
        for t in range(turns):
            messages.append({"role": "user", "content": FIXTURE_PROMPTS[t]})
            r = gen.generate([(gen.render(messages, [FIXTURE_TOOL]), {"max_tokens": max_tokens, "temperature": 0.0})])[0]
            texts.append(r["tokens"])
            seconds += r["gen_s"]
            reused.append(r["reused_tokens"])
            messages.append({"role": "assistant", "content": parse_qwen_output(r["text"])["content"] or "One moment."})
        runs[slots] = {"texts": texts, "s": round(seconds, 2), "reused": reused, "prompt_tokens": r["prompt_tokens"]}
    return {"identical": runs[0]["texts"] == runs[1]["texts"], "turns_equal": [a == b for a, b in zip(
                runs[0]["texts"], runs[1]["texts"])], "uncached_s": runs[0]["s"], "cached_s": runs[1]["s"],
            "reused_tokens": runs[1]["reused"], "prompt_tokens_last_turn": runs[1]["prompt_tokens"]}


def check_decode_speed(device: int = 0, context: int = 7000, new_tokens: int = 48) -> dict:
    """Seconds per decoded token of the NF4 student at a long context, with Transformers' own
    single-token attention and cache and with ours."""
    import torch
    from transformers import DynamicCache
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import AttentionInterface

    from smallagent.cli import load_study

    student = load_study()["revisions"]["student"]
    gen = Generator(student["repo"], student["rev"], device)
    text = " ".join(f"Booking {i} costs {i * 7 % 900} dollars and leaves at {i % 24}:00." for i in range(context // 10))
    ids = torch.tensor([gen.tok(text, add_special_tokens=False)["input_ids"][:context]], device=gen.model.device)
    seconds, tokens = {}, {}
    for name in ("stock", "grouped_attention", "grouped_attention_and_buffer"):
        AttentionInterface.register("sdpa", sdpa_attention_forward) if name == "stock" else attention.install()
        cache = attention.buffer_cache() if name.endswith("buffer") else DynamicCache()
        with torch.inference_mode():
            step = gen.model(input_ids=ids, past_key_values=cache, logits_to_keep=1).logits[:, -1:].argmax(-1)
            out = [step]
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(new_tokens):
                out.append(gen.model(input_ids=out[-1], past_key_values=cache).logits[:, -1:].argmax(-1))
            torch.cuda.synchronize(device)
            seconds[name] = round((time.perf_counter() - t0) / new_tokens, 4)
        tokens[name] = torch.cat(out, dim=1)[0].tolist()
    return {"context": ids.shape[1], "s_per_token": seconds,
            "identical": len({tuple(t) for t in tokens.values()}) == 1,
            "speedup": round(seconds["stock"] / seconds["grouped_attention_and_buffer"], 2)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="smallagent.serve")
    p.add_argument("--repo", required=True)
    p.add_argument("--rev", required=True)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--name", default="local")
    p.add_argument("--adapter")
    p.add_argument("--batch-window-ms", type=int, default=0)
    p.add_argument("--prefix-slots", type=int, default=0, help="conversations whose KV cache is kept")
    p.add_argument("--engine", choices=["transformers", "vllm"], default="transformers")
    p.add_argument("--calls")
    a = p.parse_args(argv)
    import uvicorn

    if a.engine == "vllm":
        if a.adapter:
            raise SystemExit("--adapter is not supported with --engine vllm yet")
        from smallagent.vllm_engine import VllmEngine, exit_on_sigterm

        exit_on_sigterm()
        engine = VllmEngine(a.repo, a.rev, a.device, a.port + 1000, CONTEXT_CAP)
        try:
            uvicorn.run(make_app(engine, engine, a.name, a.calls), host="127.0.0.1", port=a.port,
                        log_level="warning")
        finally:
            engine.close()
        return
    gen = Generator(a.repo, a.rev, a.device, a.adapter, a.prefix_slots)
    batcher = Batcher(gen.generate, window_ms=a.batch_window_ms)
    app = make_app(gen, batcher, a.name, a.calls)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
