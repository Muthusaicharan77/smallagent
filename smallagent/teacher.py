"""Teacher-trace generation: rollouts on synthetic tasks, kept only if execution accepts them.

The append-only ledger out/data/teacher-attempts.jsonl holds every finished attempt with its
accepted training row, so a later session continues where the last one stopped.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from smallagent.data import next_attempt, size_plan, summarize_attempts, write_jsonl
from smallagent.pilot import all_failing

TRACE_SIMULATOR = "qwen3-4b-trace-nf4"
# Extra instructions for the teacher while it writes training conversations. They are not part of the
# saved rows, and no arm sees them in the evaluation.
GUIDANCE = """Work in this order:
1. Look up the customer's account and the record they mean before you change anything. If they have several lines, \
orders or reservations, check them until you find the one they named.
2. Use only IDs that a tool returned. Never build an ID from what the customer says, for example from the last digits \
of a card.
3. Describe the exact change, with any fee and the payment method, and ask the customer to confirm it.
4. Only after a clear yes, make the change once. Then tell the customer it is done."""
GPUS = 2  # one T4 for the teacher, one for the simulated user
PILOT_COUNTS = {"train": 30, "holdout": 10}


def read_ledger(path: Path) -> list[dict]:
    """Complete ledger lines; a last line cut off by a stopped session is ignored."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def collect(plan: dict, ledger: Path, run_one, seeds, concurrency: int = 1, hours: float = 8.0) -> list[dict]:
    """Run attempts until the plan is done or no new attempt may start (hours)."""
    attempts = read_ledger(ledger)
    write_jsonl(ledger, attempts)  # drops a cut-off last line before appending
    deadline = time.monotonic() + hours * 3600
    running: dict = {}
    with ThreadPoolExecutor(concurrency) as pool:
        while True:
            while len(running) < concurrency and time.monotonic() < deadline:
                nxt = next_attempt(attempts, plan, seeds, running={k[:3] for k in running.values()})
                if nxt is None:
                    break
                running[pool.submit(run_one, *nxt)] = nxt
            if not running:
                return attempts
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                domain, split, index, seed = running.pop(fut)
                row = {"domain": domain, "split": split, "index": index, "trace_seed": seed, **fut.result()}
                attempts.append(row)
                with open(ledger, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                print(domain, split, index, seed, "accepted" if row["accepted"] else row["reason"],
                      f"{row['wall_s']} s", flush=True)
                if all_failing(attempts, limit=4):
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise SystemExit("stopped: the last four attempts ended in model or server errors")


def _dialogue(simulation: dict) -> list[dict]:
    """Compact conversation for reviewing rejected attempts."""
    return [{"role": m["role"], "content": m.get("content"),
             "calls": [[c["name"], c["arguments"]] for c in m.get("tool_calls") or []]}
            for m in simulation["messages"]]


def guided_plan(cfg: dict) -> dict:
    """Targets of the guided sessions; tasks already tried without guidance are not repeated."""
    from smallagent.bench import DOMAINS

    return {d: {"train": {"target": cfg["target_train_per_domain"], "ceiling": 180},
                "holdout": {"target": cfg["holdout_per_domain"], "ceiling": 40}} for d in DOMAINS}


def make_runner(study: dict, guided: bool = False):
    """run_one(domain, split, index, seed): one rollout, judged and encoded with the student tokenizer."""
    from tau2.data_model.simulation import SimulationRun
    from transformers import AutoTokenizer

    from smallagent.bench import DOMAINS, rollout
    from smallagent.synth import check_split_overlap, check_task, judge_trace, make_tasks
    from smallagent.train import encode_trace

    cfg, student = study["data"], study["revisions"]["student"]
    tok = AutoTokenizer.from_pretrained(student["repo"], revision=student["rev"])
    tasks = {(d, "train"): make_tasks(d, cfg["train_seed"], 180, "train") for d in DOMAINS}
    tasks.update({(d, "holdout"): make_tasks(d, cfg["holdout_seed"], 40, "holdout") for d in DOMAINS})
    for d in DOMAINS:
        check_split_overlap(tasks[d, "train"], tasks[d, "holdout"])

    def run_one(domain, split, index, seed):
        task = tasks[domain, split][index]
        if check_task(domain, task) != {"oracle": 1.0, "noop": 0.0}:
            raise RuntimeError(f"{task.id}: reference action does not decide the reward")
        ep = rollout(domain, task, "teacher", "en", seed, TRACE_SIMULATOR, GUIDANCE if guided else None)
        out = {"task_id": task.id, "wall_s": ep["wall_s"], "reward": ep["reward"], "termination": ep["termination"],
               "status": ep["status"],
               "agent_calls": ep["agent_calls"], "user_calls": ep["user_calls"], "row": None, "accepted": False,
               "guided": guided}
        if ep["status"] != "ok":
            return {**out, "reason": ep["termination"], "error": ep["error"]}
        messages = SimulationRun.model_validate(ep["simulation"]).messages
        row, reason = judge_trace(domain, task, messages, ep["reward"])
        if row is not None:
            encoded = encode_trace(row, tok, cfg["teacher_max_tokens"])
            if encoded is None:
                row, reason = None, "not_encodable"
            else:
                row["checks"]["tokens"] = len(encoded["input_ids"])
                row["checks"]["trace_seed"] = seed
                row["checks"]["guided"] = guided
        out.update(row=row, accepted=row is not None, reason=reason)
        if row is None:
            out["dialogue"] = _dialogue(ep["simulation"])
        return out

    return run_one


def build_teacher(study: dict, out_dir: Path, pilot: bool, hours: float, concurrency: int, window_ms: int,
                  prefix_slots: int = 0, guided: bool = False) -> dict:
    """One session: start both models, collect attempts, write teacher.jsonl and counts.json."""
    from loguru import logger

    from smallagent.bench import DOMAINS, configure_routes
    from smallagent.paths import write_json
    from smallagent.pilot import AGENT_PORT, USER_PORT, Server

    cfg, models = study["data"], study["revisions"]
    seeds = tuple(cfg["trace_seeds"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger, counts_path = out_dir / "teacher-attempts.jsonl", out_dir / "counts.json"
    counts = json.loads(counts_path.read_text()) if counts_path.exists() else {}
    teacher = counts.setdefault("teacher", {"sessions": []})
    spent = sum(s["gpu_hours"] for s in teacher["sessions"])
    budget = study["budget_gpu_hours"]["trace_generation"]
    if guided:
        plan = guided_plan(cfg)
    elif pilot:
        plan = {d: {s: {"target": None, "ceiling": n} for s, n in PILOT_COUNTS.items()} for d in DOMAINS}
    else:
        first = [a for a in read_ledger(ledger) if a["index"] < PILOT_COUNTS[a["split"]]]
        session = teacher["sessions"][0]
        sizing = size_plan(summarize_attempts(first, seeds), spent, budget, max(1.0, session["parallel"]),
                           cfg["target_train_per_domain"], cfg["min_train_per_domain"], cfg["holdout_per_domain"],
                           cfg["yield_floor"], gpus=GPUS)
        teacher["sizing"] = sizing
        write_json(counts_path, counts)
        if sizing["stop"]:
            raise SystemExit("stop and ask: " + "; ".join(sizing["stop"]))
        plan = sizing["plan"]
    hours = min(hours, (budget - spent) / GPUS)
    logs = out_dir.parent / "logs" / f"teacher-{len(teacher['sessions'])}"
    logger.remove()
    logs.mkdir(parents=True, exist_ok=True)
    logger.add(str(logs / "harness.log"), level="ERROR")
    run_one, before, t0 = make_runner(study, guided), len(read_ledger(ledger)), time.monotonic()
    with Server(models["student"], 1, USER_PORT, "user", window_ms, logs, prefix_slots=prefix_slots) as user, \
            Server(models["teacher"], 0, AGENT_PORT, "agent", window_ms, logs, prefix_slots=prefix_slots) as agent:
        configure_routes(agent=agent.url + "/v1", user=user.url + "/v1")
        t1 = time.monotonic()
        attempts = collect(plan, ledger, run_one, seeds, concurrency, hours)
        run_s = time.monotonic() - t1
    new = attempts[before:]
    teacher["sessions"].append({"pilot": pilot, "guided": guided, "attempts": len(new), "concurrency": concurrency, "prefix_slots": prefix_slots,
                                "gpu_hours": round(GPUS * (time.monotonic() - t0) / 3600, 4),
                                "parallel": round(sum(a["wall_s"] for a in new) / run_s, 3) if new else 1.0})
    teacher["streams"] = summarize_attempts(attempts, seeds)
    rows = [a["row"] for a in attempts if a["accepted"]]
    if len({r["checks"]["scenario_hash"] for r in rows}) != len(rows):
        raise RuntimeError("duplicate scenario among accepted traces")
    teacher["accepted_tokens"] = {d: sorted(r["checks"]["tokens"] for r in rows if r["domain"] == d) for d in DOMAINS}
    write_jsonl(out_dir / "teacher.jsonl", rows)
    write_json(counts_path, counts)
    print(json.dumps({k: teacher[k] for k in ("sessions", "streams")}, indent=2))
    return teacher
