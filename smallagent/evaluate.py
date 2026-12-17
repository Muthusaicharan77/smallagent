"""The matched evaluation: a frozen panel, one arm per session, resumable episode by episode."""
from __future__ import annotations

import json
import time
from pathlib import Path

from smallagent.paths import out_root, write_json

SIMULATOR = "qwen3-14b-nf4"


def planned(panel: dict) -> list[tuple]:
    """(seed, lang, domain, task) in run order: every cell of one seed before the next seed."""
    return [(seed, lang, domain, task) for seed in panel["seeds"] for lang in panel["languages"]
            for domain, tasks in panel["tasks"].items() for task in tasks]


def check_protocol(ep: dict, panel: dict) -> None:
    for field, want in (("simulator", panel["simulator"]), ("protocol_hash", panel["protocol"][ep["lang"]])):
        if ep[field] != want:
            raise ValueError(f"episode has {field} {ep[field]!r}, the frozen panel has {want!r}")


def scored(ep: dict) -> bool:
    """A finished episode. A context-cap hit is the model's failure; other errors are not scored."""
    return ep["status"] == "ok" or ep["termination"] == "context_cap"


def run_matrix(arm: str, panel: dict, out_dir: Path, run_one, hours: float = 8.5, limit: int | None = None) -> dict:
    """Run every unsaved episode of one arm; run_one(domain, task, lang, seed) returns an episode.

    Each one is written atomically to runs/<simulator>/<arm>/<lang>/<domain>/<task sha>/<seed>.json.
    A server error is retried once and then left unsaved.
    """
    from smallagent.bench import task_sha

    cells = planned(panel)
    path = {c: out_dir / "runs" / panel["simulator"] / arm / c[1] / c[2] / task_sha(c[3])[:16] / f"{c[0]}.json"
            for c in cells}
    for c in cells:
        if path[c].exists():
            check_protocol(json.loads(path[c].read_text()), panel)
    t0, errors, in_a_row, ran = time.monotonic(), 0, 0, 0
    for c in cells:
        if path[c].exists():
            continue
        if time.monotonic() - t0 > hours * 3600 or (limit is not None and ran >= limit):
            break
        seed, lang, domain, task = c
        for _ in range(2):
            ep = run_one(domain, task, lang, seed)
            check_protocol(ep, panel)
            if scored(ep):
                break
        ran += 1
        print(arm, lang, domain, seed, ep["termination"], "reward", ep["reward"], f"{ep['wall_s']} s",
              ep.get("error", "")[:200], flush=True)
        if scored(ep):
            write_json(path[c], ep)
            in_a_row = 0
        else:
            errors, in_a_row = errors + 1, in_a_row + 1
            if in_a_row == 2:
                raise SystemExit("stopped: two episodes in a row failed twice with server errors")
    return {"planned": len(cells), "saved": sum(p.exists() for p in path.values()), "errors": errors}


def freeze_panel(study: dict) -> dict:
    """The panel and everything that must not change once scores are visible."""
    from smallagent.bench import DOMAINS, load_tasks, protocol_hash
    from smallagent.report import make_panel

    cfg = study["eval"]
    return {"tasks": make_panel({d: load_tasks(d) for d in DOMAINS}, cfg["panel_per_domain"]),
            "seeds": cfg["seeds"], "languages": cfg["languages"], "arms": study["arms"], "simulator": SIMULATOR,
            "protocol": {lang: protocol_hash(study, SIMULATOR, lang) for lang in cfg["languages"]},
            "caps": study["caps"], "sampling": study["sampling"], "revisions": study["revisions"],
            "german_instruction": study["german_instruction"], "engine": {"name": "transformers", "prefix_slots": 1}}


def evaluate(study: dict, arm: str, hours: float, frozen: Path) -> dict:
    """One session on two GPUs: the arm's model on cuda:0, the simulated customer on cuda:1."""
    from loguru import logger

    from smallagent.bench import ARM_MODELS, SIMULATOR_MODELS, configure_routes, load_tasks, rollout
    from smallagent.pilot import AGENT_PORT, USER_PORT, Server

    panel = json.loads(frozen.read_text())
    if panel != json.loads(json.dumps(freeze_panel(study))):
        raise SystemExit(f"{frozen} no longer matches the configuration or the benchmark")
    out, models = out_root(), study["revisions"]
    adapter = None if arm in ("base", "teacher") else out / "adapters" / arm
    if adapter and not (adapter / "adapter_model.safetensors").exists():
        raise SystemExit(f"no trained adapter at {adapter}")
    logs = out / "logs" / f"evaluate-{arm}-{int(time.time())}"
    logs.mkdir(parents=True)
    logger.remove()
    logger.add(str(logs / "harness.log"), level="ERROR")
    tasks = {(d, str(t.id)): t for d in panel["tasks"] for t in load_tasks(d)}
    with Server(models[SIMULATOR_MODELS[SIMULATOR]], 1, USER_PORT, "user", 0, logs, prefix_slots=1) as user, \
            Server(models[ARM_MODELS[arm]], 0, AGENT_PORT, "agent", 0, logs, prefix_slots=1,
                   adapter=str(adapter.resolve()) if adapter else None) as agent:
        configure_routes(agent=agent.url + "/v1", user=user.url + "/v1")
        result = run_matrix(arm, panel, out, lambda d, t, lang, seed: rollout(d, tasks[d, t], arm, lang, seed, SIMULATOR),
                            hours)
        result["servers"] = {"agent": agent.get("/stats"), "user": user.get("/stats")}
    write_json(out / f"evaluate-{arm}.json", result)
    print(json.dumps(result, indent=2))
    return result
