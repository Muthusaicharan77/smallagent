"""Metrics and reports computed from saved episode files (pure Python, runs on the Pi)."""
import csv
import hashlib
import json
import math
import random
from math import comb
from pathlib import Path

from smallagent.paths import write_json


def pass_at_k(outcomes: list[int], k: int) -> float:
    """pass^k for one task: probability that k trials drawn without replacement all succeed."""
    n, s = len(outcomes), sum(1 for o in outcomes if o == 1)
    if not 1 <= k <= n:
        raise ValueError(f"k={k} must be between 1 and the number of trials {n}")
    return comb(s, k) / comb(n, k)


def task_pass_at_k(trials: dict[str, list[int]], k: int, n: int) -> float:
    """Mean pass^k over tasks; every task must have exactly n trials."""
    for task_id, outcomes in trials.items():
        if len(outcomes) != n:
            raise ValueError(f"task {task_id} has {len(outcomes)} trials, expected {n}")
    return sum(pass_at_k(o, k) for o in trials.values()) / len(trials)


def replay_results(results: dict, n: int) -> dict:
    """Recompute pass^1..pass^n from a tau2 results file. A missing reward counts as failure."""
    trials: dict[str, list[int]] = {}
    for sim in results["simulations"]:
        info = sim.get("reward_info") or {}
        reward = info.get("reward") or 0.0
        trials.setdefault(str(sim["task_id"]), []).append(1 if reward >= 1.0 else 0)
    episodes = sum(len(v) for v in trials.values())
    return {
        "tasks": len(trials),
        "episodes": episodes,
        "pass": {str(k): task_pass_at_k(trials, k, n) for k in range(1, n + 1)},
    }


def project_quota(sim_calls: float, agent_calls: float, episodes: int, hosted_episodes: int,
                  rpd: int, reserve: float = 0.2) -> dict:
    """Hosted-API requests and quota days for a panel.

    days_hosted_sim: simulator for every episode plus the hosted agent arm all go to the API.
    days_local_sim: only the hosted agent arm goes to the API (local simulator).
    A reserve of 20% is added on top of the projected requests.
    """
    sim = round(sim_calls * episodes)
    agent = round(agent_calls * hosted_episodes)
    def days(requests: float) -> int:
        return math.ceil(requests * (1 + reserve) / rpd - 1e-9)
    return {"sim_requests": sim, "agent_requests": agent, "rpd": rpd, "reserve": reserve,
            "days_hosted_sim": days(sim + agent), "days_local_sim": days(agent)}


def make_panel(tasks_by_domain: dict[str, list], size: int) -> dict:
    """Task IDs per domain: the first `size` by SHA-256 of "31:<domain>:<id>", without the pilot task.

    The pilot used the first task of each domain as the harness loads them.
    """
    panel = {}
    for domain, tasks in tasks_by_domain.items():
        ids = [str(t.id) for t in tasks[1:]]
        if len(ids) < size:
            raise ValueError(f"{domain}: {len(ids)} tasks, need {size}")
        panel[domain] = sorted(ids, key=lambda i: hashlib.sha256(f"31:{domain}:{i}".encode()).hexdigest())[:size]
    return panel


def _percentile(ordered: list[float], q: float) -> float:
    at = q * (len(ordered) - 1)
    low = math.floor(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def paired_bootstrap(a: dict, b: dict, n: int = 2000, seed: int = 314159) -> tuple[float, float]:
    """95% interval of the equal-domain mean of a - b; tasks are resampled within each domain.

    a, b: {domain: {task id: value}} over the same tasks.
    """
    if {d: set(t) for d, t in a.items()} != {d: set(t) for d, t in b.items()}:
        raise ValueError("a and b must cover the same tasks")
    diffs = [[a[d][t] - b[d][t] for t in sorted(a[d])] for d in sorted(a)]
    rng = random.Random(seed)
    means = sorted(sum(sum(rng.choices(x, k=len(x))) / len(x) for x in diffs) / len(diffs) for _ in range(n))
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _cells(episodes: list[dict], panel: dict) -> dict:
    """{(arm, lang): {domain: {task: {seed: episode}}}}, checked against the frozen panel."""
    cells: dict = {}
    for ep in episodes:
        if ep["simulator"] != panel["simulator"] or ep["protocol_hash"] != panel["protocol"][ep["lang"]]:
            raise ValueError(f"episode of another simulator or protocol: {ep['simulator']}")
        if ep["task_id"] not in panel["tasks"].get(ep["domain"], []) or ep["seed"] not in panel["seeds"]:
            raise ValueError(f"episode outside the panel: {ep['domain']} {ep['task_id']} {ep['seed']}")
        seeds = cells.setdefault((ep["arm"], ep["lang"]), {}).setdefault(ep["domain"], {}).setdefault(ep["task_id"], {})
        if ep["seed"] in seeds:
            raise ValueError(f"episode saved twice: {ep['arm']} {ep['domain']} {ep['task_id']} {ep['seed']}")
        seeds[ep["seed"]] = ep
    return cells


def _pass_values(cell: dict, panel: dict, k: int) -> dict | None:
    """{domain: {task: pass^k}}, or None if any episode of the cell is missing."""
    values: dict = {}
    for domain, tasks in panel["tasks"].items():
        for task in tasks:
            seeds = cell.get(domain, {}).get(task, {})
            if set(seeds) != set(panel["seeds"]):
                return None
            values.setdefault(domain, {})[task] = pass_at_k([1 if e["reward"] >= 1 else 0 for e in seeds.values()], k)
    return values


def _macro(values: dict) -> float:
    return sum(sum(t.values()) / len(t) for t in values.values()) / len(values)


def _communication_only(ep: dict) -> bool:
    """The right database changes, but a required phrase was not said."""
    info = ((ep.get("simulation") or {}).get("reward_info") or {}).get("reward_breakdown") or {}
    return info.get("COMMUNICATE") == 0 and all(v >= 1 for k, v in info.items() if k != "COMMUNICATE")


def summarize(episodes: list[dict], panel: dict) -> list[dict]:
    """One row per arm and language. Cells with missing episodes carry no pass rates."""
    cells, rows = _cells(episodes, panel), []
    planned = len(panel["seeds"]) * sum(len(t) for t in panel["tasks"].values())
    for arm in panel["arms"]:
        for lang in panel["languages"]:
            cell = cells.get((arm, lang), {})
            eps = [e for tasks in cell.values() for seeds in tasks.values() for e in seeds.values()]
            p1, p3 = _pass_values(cell, panel, 1), _pass_values(cell, panel, 3)
            row = {"arm": arm, "lang": lang, "simulator": panel["simulator"], "episodes": len(eps), "planned": planned,
                   "complete": p1 is not None, "pass1": None, "pass1_low": None, "pass1_high": None, "pass3": None,
                   **{f"pass1_{d}": None for d in panel["tasks"]}}
            if p1 is not None:
                zero = {d: {t: 0.0 for t in v} for d, v in p1.items()}
                low, high = paired_bootstrap(p1, zero)
                row.update(pass1=_macro(p1), pass1_low=low, pass1_high=high, pass3=_macro(p3),
                           **{f"pass1_{d}": sum(v.values()) / len(v) for d, v in p1.items()})
            walls = sorted(e["wall_s"] for e in eps)
            row.update(max_steps=sum("max_steps" in e["termination"] for e in eps),
                       too_many_errors=sum("too_many_errors" in e["termination"] for e in eps),
                       context_cap=sum(e["termination"] == "context_cap" for e in eps),
                       communication_only=sum(_communication_only(e) for e in eps),
                       wall_p50_s=_percentile(walls, 0.5) if walls else None,
                       wall_p95_s=_percentile(walls, 0.95) if walls else None)
            rows.append(row)
    return rows


def compare(episodes: list[dict], panel: dict) -> list[dict]:
    """Paired pass^1 differences in percentage points with 95% task-bootstrap intervals, complete cells only."""
    values = {key: _pass_values(cell, panel, 1) for key, cell in _cells(episodes, panel).items()}
    pairs = [(f"{arm} - base ({lang})", (arm, lang), ("base", lang)) for arm in panel["arms"] if arm != "base"
             for lang in panel["languages"]]
    pairs += [(f"{arm}: de - en", (arm, "de"), (arm, "en")) for arm in panel["arms"]]
    out = []
    for name, a, b in pairs:
        if values.get(a) and values.get(b):
            low, high = paired_bootstrap(values[a], values[b])
            out.append({"name": name, "pass1_points": 100 * (_macro(values[a]) - _macro(values[b])),
                        "low": 100 * low, "high": 100 * high})
    return out


def write_report(runs: Path, panel_path: Path, out_dir: Path) -> dict:
    """results.csv, comparisons.json from every saved episode under runs/."""
    panel = json.loads(panel_path.read_text())
    episodes = [json.loads(p.read_text()) for p in sorted(runs.rglob("*.json"))]
    rows, comparisons = summarize(episodes, panel), compare(episodes, panel)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    write_json(out_dir / "comparisons.json", comparisons)
    return {"rows": rows, "comparisons": comparisons}
