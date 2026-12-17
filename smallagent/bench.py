"""tau2-bench access: task loading, the German user simulator and rollouts.

Imports tau2 lazily so the package stays importable where the harness is not installed.
"""
from __future__ import annotations

DOMAINS = ("airline", "retail", "telecom")


def load_tasks(domain: str) -> list:
    """The pinned default task set of a domain (tau2 v0.2.0 tasks.json), sorted by task ID."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; expected one of {DOMAINS}")
    from tau2.registry import registry

    return sorted(registry.get_tasks_loader(domain)(), key=lambda t: str(t.id))


import hashlib
import json
import re
import threading
import time
import uuid

ARM_MODELS = {"base": "student", "teacher-only": "student", "mixed": "student", "teacher": "teacher"}
SIMULATOR_MODELS = {"qwen3-14b-nf4": "teacher", "qwen3-14b-awq": "teacher_awq", "qwen3-4b-trace-nf4": "student"}

# Loopback chat-completions bases for the agent and the simulated user, set by the stage that
# starts the servers: {"agent": "http://127.0.0.1:8001/v1", "user": "http://127.0.0.1:8002/v1"}.
ROUTES: dict[str, str] = {}
_REGISTER_LOCK = threading.Lock()
_GERMAN = None


def configure_routes(agent: str, user: str) -> None:
    ROUTES.update(agent=agent, user=user)


def task_sha(task_id) -> str:
    return hashlib.sha256(str(task_id).encode()).hexdigest()


def protocol_hash(study: dict, simulator: str, lang: str) -> str:
    """Everything that must match for two episodes to be comparable."""
    rev = study["revisions"]
    sim_model = SIMULATOR_MODELS.get(simulator)
    proto = {
        "tau2": rev["tau2"],
        "caps": study["caps"],
        "sampling": study["sampling"],
        "simulator": simulator,
        "simulator_rev": rev[sim_model]["rev"] if sim_model else rev["hosted"],
        "user": "smallagent_de" if lang == "de" else "user_simulator",
        "german_instruction": study["german_instruction"] if lang == "de" else None,
    }
    return hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()


_ENTITY_IDS = re.compile(r"#W\d{7}|\b[a-z]+_[a-z]+_\d{4}\b|\b(?=[A-Z]*\d)(?=\d*[A-Z])[A-Z0-9]{6}\b")


def benchmark_fingerprints() -> set[str]:
    """User, order and reservation IDs and call reasons of the official tasks (overlap filter)."""
    found = set()
    for domain in DOMAINS:
        for task in load_tasks(domain):
            found.update(_ENTITY_IDS.findall(task.model_dump_json()))
            reason = getattr(task.user_scenario.instructions, "reason_for_call", None)
            if reason and len(reason) >= 20:
                found.add(" ".join(reason.split()))
    return found


def count_calls(messages: list[dict]) -> dict:
    """Model calls and token usage per role from a simulation's messages.

    Only generated messages carry usage: the fixed greeting and tool results do not count.
    Simulated-user messages that call user-side tools count as user calls.
    """
    usage = {r: {"prompt_tokens": 0, "completion_tokens": 0} for r in ("agent", "user")}
    calls = {"agent": 0, "user": 0}
    for m in messages:
        role = {"assistant": "agent", "user": "user"}.get(m.get("role"))
        u = m.get("usage")
        if role is None or not u:
            continue
        calls[role] += 1
        usage[role]["prompt_tokens"] += u.get("prompt_tokens") or 0
        usage[role]["completion_tokens"] += u.get("completion_tokens") or 0
    return {"agent_calls": calls["agent"], "user_calls": calls["user"], "usage": usage}


def german_user_class():
    """The registered German user simulator: tau2's simulator plus the fixed instruction."""
    global _GERMAN
    with _REGISTER_LOCK:
        if _GERMAN is not None:
            return _GERMAN
        from tau2.registry import registry
        from tau2.user.user_simulator import UserSimulator

        from smallagent.cli import load_study
        instruction = load_study()["german_instruction"]

        class GermanUserSimulator(UserSimulator):
            @property
            def system_prompt(self) -> str:
                return super().system_prompt + "\n\n" + instruction

        registry.register_user(GermanUserSimulator, "smallagent_de")
        _GERMAN = GermanUserSimulator
        return _GERMAN


def _llm_args(role: str, tag: str, study: dict, guidance: str | None = None) -> dict:
    args = {"api_base": ROUTES[role], "api_key": "local", "max_tokens": study["caps"]["gen_tokens"],
            "num_retries": 0, "timeout": 900, "extra_body": {"tag": tag, "role": role}}
    if guidance:
        args["extra_body"]["guidance"] = guidance
    if role == "user":
        args.update(temperature=study["sampling"]["user_temperature"], top_p=study["sampling"]["user_top_p"])
    else:
        args.update(temperature=0.0)
    return args


def rollout(domain: str, task, arm: str, lang: str, seed: int, simulator: str,
            guidance: str | None = None) -> dict:
    """One bounded τ² episode with local models behind ROUTES. Never raises for model errors."""
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.run import run_task

    from smallagent.cli import load_study
    study = load_study()
    if lang not in ("en", "de"):
        raise ValueError(f"unknown language {lang!r}")
    user = "user_simulator"
    if lang == "de":
        german_user_class()
        user = "smallagent_de"
    tag = f"{arm}/{lang}/{domain}/{task.id}/{seed}/{uuid.uuid4().hex[:8]}"
    ep = {"arm": arm, "simulator": simulator, "protocol_hash": protocol_hash(study, simulator, lang),
          "lang": lang, "domain": domain, "task_id": str(task.id), "task_sha256": task_sha(task.id),
          "seed": seed, "tag": tag}
    t0 = time.perf_counter()
    try:
        sim = run_task(domain=domain, task=task, agent="llm_agent", user=user,
                       llm_agent=f"openai/{arm}", llm_args_agent=_llm_args("agent", tag, study, guidance),
                       llm_user=f"openai/{simulator}", llm_args_user=_llm_args("user", tag, study),
                       max_steps=study["caps"]["harness_steps"],
                       max_errors=study["caps"]["consecutive_tool_errors"],
                       evaluation_type=EvaluationType.ALL, seed=seed)
        dump = sim.model_dump(mode="json")
        ep.update(status="ok", reward=float(sim.reward_info.reward) if sim.reward_info else 0.0,
                  termination=str(dump.get("termination_reason")), **count_calls(dump["messages"]),
                  simulation=dump)
    except Exception as e:  # recorded in the same trial key, reward 0
        msg = f"{type(e).__name__}: {e}"
        ep.update(status="error", reward=0.0, error=msg[:2000],
                  termination="context_cap" if "context_cap" in msg else "error",
                  agent_calls=None, user_calls=None, usage=None)
    ep["wall_s"] = round(time.perf_counter() - t0, 3)
    return ep
