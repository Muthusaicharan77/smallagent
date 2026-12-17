"""Metrics and reports computed from saved episode files (pure Python, runs on the Pi)."""
import hashlib
import math
import random
from math import comb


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
