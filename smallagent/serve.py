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


class Generator:
    """A Qwen model in NF4 with FP16 compute and SDPA attention on one GPU."""

    def __init__(self, repo: str, rev: str, device: int, adapter: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        use_efficient_attention()
        self.torch = torch
        self.device = device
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
        text = self.tok.apply_chat_template(to_template_messages(messages), tools=tools or None,
                                            add_generation_prompt=True, tokenize=False,
                                            enable_thinking=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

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
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**enc, **kwargs)
        gen_s = time.perf_counter() - t0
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
                            "gen_s": gen_s, "batch": len(batch)})
        return results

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
        ids = gen.render(body["messages"], body.get("tools"))
        tag, role = body.get("tag"), body.get("role")
        if not fits_context(len(ids), max_new, CONTEXT_CAP):
            log_call({"tag": tag, "role": role, "prompt_tokens": len(ids), "error": "context_cap"})
            return JSONResponse(status_code=400, content={"error": {
                "message": f"context_cap: {len(ids)} prompt + {max_new} new > {CONTEXT_CAP}",
                "type": "invalid_request_error", "code": "context_cap"}})
        out = batcher.submit(ids, params)
        parsed = parse_qwen_output(out["text"])
        resp = chat_response(name, parsed, out["prompt_tokens"], len(out["tokens"]), out["hit_length"],
                             raw_text=out["text"], extra={"gen_s": out["gen_s"], "batch": out["batch"]})
        log_call({"tag": tag, "role": role, "prompt_tokens": out["prompt_tokens"],
                  "completion_tokens": len(out["tokens"]), "error": parsed["error"],
                  "finish": resp["choices"][0]["finish_reason"], "n_calls": len(parsed["tool_calls"]),
                  "gen_s": round(out["gen_s"], 3), "wall_s": round(time.perf_counter() - t0, 3),
                  "batch": out["batch"], "sampling": {k: params[k] for k in ("temperature", "top_p", "seed")}})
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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="smallagent.serve")
    p.add_argument("--repo", required=True)
    p.add_argument("--rev", required=True)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--name", default="local")
    p.add_argument("--adapter")
    p.add_argument("--batch-window-ms", type=int, default=0)
    p.add_argument("--calls")
    a = p.parse_args(argv)
    import uvicorn

    gen = Generator(a.repo, a.rev, a.device, a.adapter)
    batcher = Batcher(gen.generate, window_ms=a.batch_window_ms)
    app = make_app(gen, batcher, a.name, a.calls)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
