"""Generation through vLLM: many conversations share one GPU, and repeated prompt prefixes are reused.

Prompts are still rendered, capped, parsed and logged by smallagent.serve. vLLM runs in its own
environment (.vllm, see scripts/setup_vllm.sh) and only sees prompt token IDs.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODEL = "model"


def exit_on_sigterm() -> None:
    """Turn SIGTERM into SystemExit so that `finally` blocks run; uvicorn re-raises it on shutdown."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def spawn(cmd: list[str], **kwargs) -> subprocess.Popen:
    return subprocess.Popen(cmd, start_new_session=True, **kwargs)


def stop(proc: subprocess.Popen, grace_s: float = 20) -> None:
    """Stop a spawned process and every worker it started, so that the GPU is free again."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(grace_s)
        except subprocess.TimeoutExpired:
            pass


def complete(url: str, ids: list[int], params: dict, stop_ids: list[int], timeout: float = 900) -> dict:
    """One completion, in the result format of serve.Generator.generate."""
    body = {"model": MODEL, "prompt": list(ids), "max_tokens": params["max_tokens"],
            "temperature": float(params.get("temperature") or 0.0), "top_p": float(params.get("top_p") or 1.0),
            "top_k": -1, "seed": params.get("seed"), "stop_token_ids": list(stop_ids),
            "skip_special_tokens": False, "spaces_between_special_tokens": False}
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"vLLM answered {e.code}: {e.read()[:500]!r}") from e
    choice, usage = data["choices"][0], data["usage"]
    capped = choice["finish_reason"] == "length"
    return {"text": re.sub(r"(<\|im_end\|>|<\|endoftext\|>)$", "", choice["text"]),
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"] - (0 if capped else 1),  # without the end token
            "hit_length": capped, "gen_s": time.perf_counter() - t0, "batch": 1,
            "reused_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0}


class VllmEngine:
    """A vLLM server on one GPU with the render / submit / stats interface that make_app uses."""

    def __init__(self, repo: str, rev: str, device: int, port: int, context: int, max_seqs: int = 8,
                 load_timeout_s: int = 2400):
        from transformers import AutoTokenizer, GenerationConfig

        self.tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        eos = GenerationConfig.from_pretrained(repo, revision=rev).eos_token_id
        self.stop_ids = eos if isinstance(eos, list) else [eos]
        self.device, self.url = device, f"http://127.0.0.1:{port}"
        cmd = [str(REPO / ".vllm/bin/vllm"), "serve", repo, "--revision", rev, "--tokenizer-revision", rev,
               "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(port), "--dtype", "float16",
               "--max-model-len", str(context), "--max-num-seqs", str(max_seqs),
               "--gpu-memory-utilization", "0.93", "--enable-prefix-caching", "--enable-prompt-tokens-details",
               "--generation-config", "vllm", "--disable-log-requests"]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(device), "VLLM_NO_USAGE_STATS": "1"}
        self.proc = spawn(cmd, env=env)
        try:
            self._wait_ready(repo, load_timeout_s)
        except BaseException:
            self.close()
            raise

    def _wait_ready(self, repo: str, timeout_s: float) -> None:
        t0 = time.monotonic()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {self.proc.returncode} while loading {repo}")
            try:
                urllib.request.urlopen(self.url + "/health", timeout=5).close()
                return
            except OSError:
                if time.monotonic() - t0 > timeout_s:
                    raise RuntimeError(f"vLLM not ready after {timeout_s} s")
                time.sleep(3)

    def render(self, messages: list[dict], tools: list[dict] | None) -> list[int]:
        from smallagent.serve import render_prompt

        return render_prompt(self.tok, messages, tools)

    def submit(self, ids: list[int], params: dict) -> dict:
        return complete(self.url, ids, params, self.stop_ids)

    def stats(self) -> dict:
        with urllib.request.urlopen(self.url + "/metrics", timeout=30) as r:
            text = r.read().decode()
        found = {k: sum(float(v) for v in re.findall(rf"^vllm:{k}(?:_total)?(?:{{[^}}]*}})? (\S+)$", text, re.M))
                 for k in ("num_preemptions", "prefix_cache_queries", "prefix_cache_hits")}
        used = subprocess.run(["nvidia-smi", f"--id={self.device}", "--query-gpu=memory.used",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        return {"engine": "vllm", "device": self.device, "vram_used_mib": int(used) if used.isdigit() else None,
                **found}

    def close(self) -> None:
        stop(self.proc)
