"""Metrics and reports computed from saved episode files (pure Python, runs on the Pi)."""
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
