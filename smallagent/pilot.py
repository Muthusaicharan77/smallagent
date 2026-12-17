"""Timing pilot on two GPUs: agent model on cuda:0, simulated user on cuda:1.

Twelve episodes per mode: the lexicographically first task of each domain, English and German,
arms base and teacher, seed 17, against the local 14B simulator. Results go to out/pilot.json
under local_eval["c<concurrency>"]; full episodes to out/pilot/c<concurrency>/.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from smallagent.paths import out_root, write_json

REPO = Path(__file__).resolve().parent.parent
PILOT_SEED = 17
PILOT_ARMS = ("base", "teacher")
PILOT_SIMULATOR = "qwen3-14b-nf4"
MIN_SPEEDUP = 1.5
AGENT_PORT, USER_PORT = 8001, 8002


def summarize_mode(episodes: list[dict], wall_total_s: float, concurrency: int) -> dict:
    """Counts, timing and token usage of one pilot mode (model loading excluded)."""
    done = [e for e in episodes if e["status"] == "ok"]
    slowest: dict[str, float] = {}
    for e in episodes:
        slowest[e["arm"]] = max(slowest.get(e["arm"], 0.0), e["wall_s"])
    return {"concurrency": concurrency, "episodes": len(episodes), "completed": len(done),
            "errors": len(episodes) - len(done), "wall_total_s": round(wall_total_s, 1),
            "wall_per_episode_s": round(wall_total_s / len(episodes), 2) if episodes else None,
            "slowest_episode_s": slowest}


def all_failing(episodes: list[dict], limit: int) -> bool:
    """True if the last `limit` episodes all ended in a model or server error (not a token cap)."""
    last = episodes[-limit:]
    return len(last) == limit and all(
        e["status"] == "error" and e.get("termination") != "context_cap" for e in last)


def batching_decision(check: dict | None, single: dict, concurrent: dict) -> dict:
    """Adopt batching only for identical greedy outputs and at least 1.5x less wall time."""
    identical = bool(check and check.get("identical"))
    speedup = single["wall_per_episode_s"] / concurrent["wall_per_episode_s"]
    return {"identical_outputs": identical, "speedup": round(speedup, 3), "min_speedup": MIN_SPEEDUP,
            "adopt": identical and speedup >= MIN_SPEEDUP}


def mode_name(concurrency: int, prefix_slots: int, engine: str = "transformers") -> str:
    return f"c{concurrency}" + ("-vllm" if engine == "vllm" else "-cache" if prefix_slots else "")


class Server:
    """A smallagent.serve subprocess, used as a context manager."""

    def __init__(self, model: dict, device: int, port: int, name: str, window_ms: int,
                 workdir: Path, adapter: str | None = None, load_timeout_s: int = 2700,
                 prefix_slots: int = 0, engine: str = "transformers"):
        workdir.mkdir(parents=True, exist_ok=True)
        self.url = f"http://127.0.0.1:{port}"
        self.calls = workdir / f"calls-{name}.jsonl"
        self.log_path = workdir / f"serve-{name}.log"
        self.timeout = load_timeout_s
        self.cmd = [sys.executable, "-m", "smallagent.serve", "--repo", model["repo"],
                    "--rev", model["rev"], "--device", str(device), "--port", str(port),
                    "--name", name, "--batch-window-ms", str(window_ms), "--calls", str(self.calls),
                    "--prefix-slots", str(prefix_slots), "--engine", engine]
        if adapter:
            self.cmd += ["--adapter", adapter]

    def get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=30) as r:
            return json.load(r)

    def __enter__(self) -> "Server":
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, cwd=REPO, stdout=self.log, stderr=subprocess.STDOUT,
                                     env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        t0 = time.monotonic()
        try:
            while True:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited: {self.log_path.read_text()[-3000:]}")
                try:
                    self.get("/health")
                    break
                except OSError:
                    if time.monotonic() - t0 > self.timeout:
                        raise RuntimeError(f"server not ready after {self.timeout} s: {self.log_path}")
                    time.sleep(3)
        except BaseException:
            self.__exit__()
            raise
        self.load_s = round(time.monotonic() - t0, 1)
        return self

    def __exit__(self, *exc) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()

    def rows(self) -> list[dict]:
        if not self.calls.exists():
            return []
        return [json.loads(line) for line in self.calls.read_text().splitlines()]


def route_evidence(rows: list[dict]) -> dict:
    """What one route answered: parsed replies, parsed tool calls, errors and speed."""
    ok = [r for r in rows if not r.get("error")]
    gen = sum(r["gen_s"] for r in ok)
    return {"requests": len(rows), "parsed": len(ok),
            "with_tool_calls": sum(1 for r in ok if r.get("n_calls")),
            "bad_arguments": sum(1 for r in rows if r.get("error") == "bad_arguments"),
            "context_cap": sum(1 for r in rows if r.get("error") == "context_cap"),
            "length_capped": sum(1 for r in rows if r.get("finish") == "length"),
            "max_batch": max((r["batch"] for r in ok), default=0),
            "mean_call_s": round(gen / len(ok), 2) if ok else None}


def run_pilot(concurrency: int, window_ms: int, prefix_slots: int = 0, engine: str = "transformers",
              repeats: int = 1) -> dict:
    from loguru import logger

    from smallagent.bench import ARM_MODELS, DOMAINS, SIMULATOR_MODELS, configure_routes, load_tasks, rollout
    from smallagent.cli import load_study

    models = load_study()["revisions"]
    mode = mode_name(concurrency, prefix_slots, engine)
    simulator = "qwen3-14b-awq" if engine == "vllm" else PILOT_SIMULATOR
    arm_models = {**ARM_MODELS, **({"teacher": "teacher_awq"} if engine == "vllm" else {})}
    work = out_root() / "pilot" / mode
    if work.exists():
        raise SystemExit(f"{work} already exists; a pilot mode runs once per output root")
    work.mkdir(parents=True)
    logger.remove()
    logger.add(str(work / "harness.log"), level="WARNING")
    first = {d: load_tasks(d)[0] for d in DOMAINS}
    episodes, wall, servers = [], 0.0, {}
    with Server(models[SIMULATOR_MODELS[simulator]], 1, USER_PORT, "user", window_ms, work,
                prefix_slots=prefix_slots, engine=engine) as user:
        for arm in PILOT_ARMS:
            with Server(models[arm_models[arm]], 0, AGENT_PORT, f"agent-{arm}", window_ms, work,
                        prefix_slots=prefix_slots, engine=engine) as agent:
                configure_routes(agent=agent.url + "/v1", user=user.url + "/v1")
                t0 = time.perf_counter()
                with ThreadPoolExecutor(concurrency) as pool:
                    futures = [pool.submit(rollout, d, first[d], arm, lang, PILOT_SEED + 1000 * n, simulator)
                               for n in range(repeats) for d in DOMAINS for lang in ("en", "de")]
                    for fut in as_completed(futures):
                        ep = fut.result()
                        episodes.append(ep)
                        write_json(work / f"{arm}-{ep['lang']}-{ep['domain']}-{ep['seed']}.json", ep)
                        print(mode, arm, ep["lang"], ep["domain"], ep["status"], ep["termination"],
                              "reward", ep["reward"], "wall_s", ep["wall_s"], ep.get("error", ""), flush=True)
                        if all_failing(episodes, limit=2):
                            pool.shutdown(wait=False, cancel_futures=True)
                            raise SystemExit(f"pilot stopped: episodes keep failing, see {work}")
                wall += time.perf_counter() - t0
                servers[f"agent-{arm}"] = {**agent.get("/stats"), "load_s": agent.load_s,
                                           **route_evidence(agent.rows())}
        servers["user"] = {**user.get("/stats"), "load_s": user.load_s, **route_evidence(user.rows())}
        servers["user"]["telecom_tool_calls"] = sum(
            1 for r in user.rows() if r.get("n_calls") and "/telecom/" in (r.get("tag") or ""))
    result = summarize_mode(episodes, wall, concurrency)
    result.update(window_ms=window_ms, prefix_slots=prefix_slots, simulator=simulator, engine=engine, repeats=repeats, seed=PILOT_SEED, servers=servers,
                  reserved_tasks={d: str(t.id) for d, t in first.items()},
                  records=[{k: v for k, v in e.items() if k != "simulation"} for e in episodes])
    path = out_root() / "pilot.json"
    pilot = json.loads(path.read_text()) if path.exists() else {}
    modes = pilot.setdefault("local_eval", {})
    modes[mode] = result
    if "c1" in modes and prefix_slots:
        pilot["prefix_cache_speedup"] = round(
            modes["c1"]["wall_per_episode_s"] / result["wall_per_episode_s"], 3)
    if "c1" in modes and concurrency > 1 and not prefix_slots and engine == "transformers":
        check_path = out_root() / "batching_check.json"
        check = json.loads(check_path.read_text()) if check_path.exists() else None
        pilot["batching"] = {**batching_decision(check, modes["c1"], result), "check": check}
    write_json(path, pilot)
    return result
