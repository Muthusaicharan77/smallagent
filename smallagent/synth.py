"""Synthetic customer-service tasks on fresh records, and acceptance of teacher traces.

Each task clones one customer's connected records from a domain database into fresh IDs with
synthetic names and contact data, so no official task's customer is reused. One write action per
domain: retail cancels a pending order, airline adds one paid bag, telecom enables roaming.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from functools import lru_cache

NAMESPACE = {"train": "8", "holdout": "9"}  # first digit of every fresh numeric ID
RESERVATION_PREFIX = {"train": "K", "holdout": "Q"}
ID_KEYS = {"user_id", "order_id", "reservation_id", "customer_id", "line_id", "bill_id", "device_id",
           "phone_number", "email"}
FIRST = ("Anneke Bastian Celine Darius Elif Florian Greta Henrik Ilka Jonas Katja Lennart Marit Nils Oda "
         "Pascal Quirin Ronja Soren Tilda Ulrich Vera Wiebke Yannick Zora Matteo Priya Tomasz Aylin Kofi").split()
LAST = ("Albers Brandt Claasen Dietz Ebert Falk Gerdes Hansen Ihde Jansen Keller Lorenz Maurer Nolte Otten "
        "Petersen Quandt Reimers Seidel Thoma Ulmer Voss Wendt Yilmaz Ziegler Okafor Moreau Novak Iyer Rossi").split()
STREETS = "Linden Harbor Meadow Station Mill Garden Bridge Orchard Forest Market".split()
COUNTRIES = "France Japan Spain Canada Italy Portugal Norway Brazil Greece Ireland Austria Mexico".split()
AIRLINE_TODAY = "2024-05-15"

_YES = re.compile(r"\b(yes|yeah|yep|confirm|confirmed|correct|go ahead|proceed|sure|please do)\b", re.I)
_NO = re.compile(r"\b(no|not|don't|do not|wait|stop|cancel that)\b", re.I)
_ABROAD = re.compile(r"\b(abroad|travel\w*|trip|overseas|roaming)\b", re.I)


def _constructor(domain: str):
    from tau2.registry import registry
    return registry.get_env_constructor(domain)


def new_environment(domain: str, task=None):
    """A fresh environment, with the task's own records loaded if a task is given."""
    env = _constructor(domain)()
    if task is not None:
        env.set_state(task.initial_state.initialization_data, None, [])
    return env


@lru_cache(maxsize=None)
def _base_json(domain: str) -> str:
    return json.dumps(new_environment(domain).tools.db.model_dump(mode="json"))


def _ids(node) -> set[str]:
    if isinstance(node, list):
        return set().union(*map(_ids, node)) if node else set()
    if not isinstance(node, dict):
        return set()
    own = {v for k, v in node.items() if k in ID_KEYS and isinstance(v, str)}
    return own.union(*map(_ids, node.values()))


@lru_cache(maxsize=None)
def _base_ids(domain: str) -> frozenset:
    return frozenset(_ids(json.loads(_base_json(domain))))


def fixture_ids(domain: str, task) -> set[str]:
    """IDs and contact keys that belong to this task's synthetic customer."""
    return _ids(task.initial_state.initialization_data.agent_data) - _base_ids(domain)


class _Fresh:
    """Fresh identifiers and contact data for one task."""

    def __init__(self, domain: str, split: str, rng: random.Random):
        self.rng, self.ns, self.split, self.base = rng, NAMESPACE[split], split, _base_json(domain)
        self.used: set[str] = set()
        self.first, self.last = rng.choice(FIRST), rng.choice(LAST)

    def _unique(self, make) -> str:
        while True:
            value = make()
            if value not in self.used and f'"{value}"' not in self.base:
                self.used.add(value)
                return value

    def number(self, prefix: str, digits: int) -> str:
        return self._unique(lambda: prefix + self.ns + "".join(self.rng.choices("0123456789", k=digits - 1)))

    def reservation(self) -> str:
        chars = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
        return self._unique(lambda: RESERVATION_PREFIX[self.split] + "".join(self.rng.choices(chars, k=5)))

    def phone(self) -> str:
        return self._unique(lambda: f"555-{self.ns}{self.rng.randrange(100):02d}-{self.rng.randrange(10000):04d}")

    def email(self) -> str:
        return self.number(f"{self.first}.{self.last}".lower(), 4) + "@example.com"

    def date(self, lo: int, hi: int) -> str:
        return f"{self.rng.randint(lo, hi)}-{self.rng.randint(1, 12):02d}-{self.rng.randint(1, 28):02d}"

    def person(self) -> dict:
        return {"first_name": self.rng.choice(FIRST), "last_name": self.rng.choice(LAST), "dob": self.date(1955, 2004)}

    def street(self) -> str:
        return f"{self.rng.randint(10, 990)} {self.rng.choice(STREETS)} Street"

    def zip(self) -> str:
        return f"{self.rng.randint(10000, 99999)}"


def _payment_methods(user: dict, f: _Fresh) -> dict[str, str]:
    """Give every stored payment method a fresh ID; returns old -> new."""
    renamed, methods = {}, {}
    for old, m in user["payment_methods"].items():
        new = f.number(old.rsplit("_", 1)[0] + "_", 7)
        renamed[old] = new
        methods[new] = {**m, "id": new}
        if "last_four" in m:
            methods[new]["last_four"] = f.number("", 4)
    user["payment_methods"] = methods
    return renamed


def _user(user: dict, f: _Fresh) -> dict[str, str]:
    user["user_id"] = f.number(f"{f.first}_{f.last}_".lower(), 4)
    user["name"] = {"first_name": f.first, "last_name": f.last}
    user["email"] = f.email()
    user["address"].update(address1=f.street(), zip=f.zip())
    return _payment_methods(user, f)


def _retail(db: dict, f: _Fresh):
    seeds = sorted(i for i, o in db["orders"].items() if o["status"] == "pending")
    seed = f.rng.choice(seeds)
    user = copy.deepcopy(db["users"][db["orders"][seed]["user_id"]])
    pay = _user(user, f)
    orders, target = {}, None
    for old in user["orders"]:
        order = copy.deepcopy(db["orders"][old])
        order.update(order_id=f.number("#W", 7), user_id=user["user_id"], address=user["address"])
        for p in order["payment_history"]:
            p["payment_method_id"] = pay[p["payment_method_id"]]
        orders[order["order_id"]] = order
        target = order if old == seed else target
    user["orders"] = list(orders)
    items = ", ".join(i["name"] for i in target["items"])
    return ({"users": {user["user_id"]: user}, "orders": orders}, "cancel_pending_order",
            {"order_id": target["order_id"], "reason": "ordered by mistake"},
            f.rng.choice([f"You want to cancel your pending order with: {items}. You ordered it by mistake.",
                          f"You placed an order by mistake ({items}) and want it cancelled.",
                          f"You need an order cancelled before it ships. It contains {items}. It was ordered by mistake."]),
            f"You are {f.first} {f.last}. Your email is {user['email']} and your zip code is "
            f"{user['address']['zip']}. The order number is {target['order_id']}.")


def _airline(db: dict, f: _Fresh):
    def ok(r):
        u = db["users"][r["user_id"]]
        return (r["status"] is None and r["cabin"] == "basic_economy" and u["membership"] == "regular"
                and r["total_baggages"] == r["nonfree_baggages"] and all(x["date"] > AIRLINE_TODAY for x in r["flights"])
                and any(m["source"] == "credit_card" for m in u["payment_methods"].values()))
    seed = f.rng.choice(sorted(i for i, r in db["reservations"].items() if ok(r)))
    user = copy.deepcopy(db["users"][db["reservations"][seed]["user_id"]])
    pay = _user(user, f)
    user["dob"] = f.date(1955, 2000)
    user["saved_passengers"] = [f.person() for _ in user["saved_passengers"]]
    booked, target = {}, None
    for old in user["reservations"]:
        r = copy.deepcopy(db["reservations"][old])
        r.update(reservation_id=f.reservation(), user_id=user["user_id"])
        r["passengers"] = [{"first_name": f.first, "last_name": f.last, "dob": user["dob"]}] \
            + [f.person() for _ in r["passengers"][1:]]
        for p in r["payment_history"]:
            p["payment_id"] = pay[p["payment_id"]]
        booked[r["reservation_id"]] = r
        target = r if old == seed else target
    user["reservations"] = list(booked)
    card = f.rng.choice(sorted((m for m in user["payment_methods"].values() if m["source"] == "credit_card"),
                               key=lambda m: m["id"]))
    trip = f"{target['origin']} to {target['destination']}"
    return ({"users": {user["user_id"]: user}, "reservations": booked}, "update_reservation_baggages",
            {"reservation_id": target["reservation_id"], "total_baggages": target["total_baggages"] + 1,
             "nonfree_baggages": target["nonfree_baggages"] + 1, "payment_id": card["id"]},
            f.rng.choice([f"You want to add one checked bag to your {trip} booking.",
                          f"You are flying {trip} and need one more checked bag on the reservation.",
                          f"You packed more than planned and want to add a single checked bag to your trip from {trip}."]),
            f"You are {f.first} {f.last}. Your user id is {user['user_id']}. The reservation is "
            f"{target['reservation_id']}. You pay any fee with your {card['brand']} credit card ending in {card['last_four']}.")


def _telecom(db: dict, f: _Fresh):
    lines = {x["line_id"]: x for x in db["lines"]}
    seeds = [(c["customer_id"], i) for c in db["customers"] if c["account_status"] == "Active"
             for i in c["line_ids"] if lines[i]["status"] == "Active"]
    cid, lid = f.rng.choice(sorted(seeds))
    customer = copy.deepcopy(next(c for c in db["customers"] if c["customer_id"] == cid))
    customer.update(customer_id=f.number("C", 4), full_name=f"{f.first} {f.last}", email=f.email(),
                    date_of_birth=f.date(1955, 2004), phone_number=f.phone())
    customer["address"].update(street=f.street(), zip_code=f.zip())
    for m in customer["payment_methods"]:
        m["account_number_last_4"] = f.number("", 4)
    devices = {x["device_id"]: x for x in db["devices"]}
    new_lines, new_devices, phones, target = [], [], {}, None
    for old in customer["line_ids"]:
        line = copy.deepcopy(lines[old])
        phones[line["phone_number"]] = number = f.phone()
        line.update(line_id=f.number("L", 4), phone_number=number)
        if line["device_id"]:
            device = {**copy.deepcopy(devices[line["device_id"]]), "device_id": f.number("D", 4)}
            device["imei"] = f.number("", 15) if device.get("imei") else device.get("imei")
            line["device_id"] = device["device_id"]
            new_devices.append(device)
        if old == lid:
            line["roaming_enabled"] = False
            target = line
        new_lines.append(line)
    new_bills = []
    for bill in (copy.deepcopy(b) for b in db["bills"] if b["bill_id"] in customer["bill_ids"]):
        bill.update(bill_id=f.number("B", 4), customer_id=customer["customer_id"])
        for item in bill["line_items"]:
            for old, new in phones.items():
                item["description"] = item["description"].replace(old, new)
        new_bills.append(bill)
    customer.update(line_ids=[x["line_id"] for x in new_lines], bill_ids=[b["bill_id"] for b in new_bills])
    country = f.rng.choice(COUNTRIES)
    data = {"customers": db["customers"] + [customer], "lines": db["lines"] + new_lines,
            "devices": db["devices"] + new_devices, "bills": db["bills"] + new_bills}
    return (data, "enable_roaming", {"customer_id": customer["customer_id"], "line_id": target["line_id"]},
            f.rng.choice([f"You are travelling to {country} and want your line to work there. You want data roaming turned on.",
                          f"You leave for {country} soon and want data roaming enabled on your line.",
                          f"You have a trip abroad to {country} and need roaming switched on for your phone line."]),
            f"You are {f.first} {f.last}, born {customer['date_of_birth']}. Your customer id is "
            f"{customer['customer_id']}. The line is {target['phone_number']}. You are travelling abroad to {country}.")


_BUILDERS = {"retail": _retail, "airline": _airline, "telecom": _telecom}


def make_tasks(domain: str, seed: int, count: int, split: str) -> list:
    """Deterministic tasks; task i does not depend on count. Even tasks state all facts at once."""
    from tau2.data_model.tasks import (Action, EvaluationCriteria, InitializationData, InitialState, RewardType,
                                       StructuredUserInstructions, Task, UserScenario)

    if split not in NAMESPACE:
        raise ValueError(f"unknown split {split!r}")
    db = json.loads(_base_json(domain))
    tasks = []
    for i in range(count):
        rng = random.Random(f"{domain}|{split}|{seed}|{i}")
        data, tool, args, reason, known = _BUILDERS[domain](db, _Fresh(domain, split, rng))
        style = ("Give your details and the full request in your first message." if i % 2 == 0 else
                 "Start with the request only. Give your account details and numbers only when the agent asks.")
        rules = (f"{style} Agree when the agent describes exactly this change and asks you to confirm. "
                 "Ask for nothing else. Once the agent says the change is done, end the conversation.")
        if domain == "telecom":
            rules += " Your phone works normally. Do not change any setting on your phone."
        tasks.append(Task(
            id=f"synth-{domain}-{split}-{seed}-{i:03d}",
            user_scenario=UserScenario(persona=None, instructions=StructuredUserInstructions(
                domain=domain, reason_for_call=reason, known_info=known, unknown_info=None, task_instructions=rules)),
            initial_state=InitialState(initialization_data=InitializationData(agent_data=data)),
            evaluation_criteria=EvaluationCriteria(
                actions=[Action(action_id="reference", requestor="assistant", name=tool, arguments=args)],
                reward_basis=[RewardType.DB])))
    return tasks


def scenario_hash(task) -> str:
    text = json.dumps([str(task.user_scenario), [a.arguments for a in task.evaluation_criteria.actions]], sort_keys=True)
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def check_split_overlap(train: list, holdout: list) -> None:
    shared = {scenario_hash(t) for t in train} & {scenario_hash(t) for t in holdout}
    if shared:
        raise ValueError(f"{len(shared)} scenario(s) appear in both splits")


def check_task(domain: str, task) -> dict:
    """Native DB reward of the reference action and of doing nothing."""
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator

    env, trajectory = new_environment(domain, task), []
    for a in task.evaluation_criteria.actions:
        tc = ToolCall(id=a.action_id, name=a.name, arguments=a.arguments, requestor="assistant")
        trajectory += [AssistantMessage(role="assistant", content=None, tool_calls=[tc]), env.get_response(tc)]
    reward = lambda t: EnvironmentEvaluator.calculate_reward(_constructor(domain), task, t).reward
    return {"oracle": reward(trajectory), "noop": reward([])}


def _agent_messages(env, messages: list) -> list[dict]:
    """The agent's own view: system prompt, dialogue and its tool calls, ending with its last turn."""
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT

    out = [{"role": "system", "content": SYSTEM_PROMPT.format(
        domain_policy=env.get_policy(), agent_instruction=AGENT_INSTRUCTION)}]
    for m in messages:
        if m.role == "tool":
            if m.requestor == "assistant":
                out.append({"role": "tool", "tool_call_id": m.id, "content": m.content or ""})
        elif m.role == "assistant":
            row = {"role": "assistant", "content": m.content or ""}
            if m.is_tool_call():
                row["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                    "name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}} for c in m.tool_calls]
            out.append(row)
        elif not m.is_tool_call():
            out.append({"role": "user", "content": m.content or ""})
    while out[-1]["role"] != "assistant":
        out.pop()
    return out


def _confirmed(domain: str, before: list) -> bool:
    """The customer's last words before the write agree to a change the agent has described."""
    talk = [m for m in before if m.role in ("assistant", "user") and not m.is_tool_call()]
    users = [i for i, m in enumerate(talk) if m.role == "user"]
    if not users:
        return False
    if domain == "telecom" and any(_ABROAD.search(talk[i].content or "") for i in users):
        return True
    last = users[-1]
    text = (talk[last].content or "").replace("\u2019", "'")
    return last >= 3 and talk[last - 1].role == "assistant" and bool(_YES.search(text)) and not _NO.search(text)


def judge_trace(domain: str, task, messages: list, reward: float) -> tuple[dict | None, str | None]:
    """(trace row, None) if the conversation may be used for training, else (None, reason)."""
    from tau2.environment.toolkit import ToolType

    if reward < 1.0:
        return None, "reward"
    env = new_environment(domain, task)
    initial = env.get_db_hash()
    own = fixture_ids(domain, task)
    gold = task.evaluation_criteria.actions[0]
    answers = {m.id: m for m in messages if m.role == "tool"}
    writes, looked_up = [], []
    for at, m in enumerate(messages):
        if m.role != "assistant" or not m.is_tool_call():
            continue
        for c in m.tool_calls:
            if not env.tools.has_tool(c.name):
                return None, "unknown_tool"
            if env.tools.tool_type(c.name) == ToolType.WRITE:
                writes.append((at, c))
                continue
            if any(k in ID_KEYS and v not in own for k, v in c.arguments.items()):
                return None, "cross_customer_lookup"
            answer = answers.get(c.id)
            if answer is not None and not answer.error:
                if c.name.startswith("find_user_id") and answer.content not in own:
                    return None, "cross_customer_lookup"
                if not writes:
                    looked_up.append(c.name)
    if [(c.name, c.arguments) for _, c in writes] != [(gold.name, gold.arguments)]:
        return None, "write_mismatch"
    if domain == "retail" and not any(n.startswith("find_user_id") for n in looked_up):
        return None, "not_authenticated"
    if not looked_up:
        return None, "not_identified"
    if not _confirmed(domain, messages[:writes[0][0]]):
        return None, "no_confirmation"
    target = new_environment(domain, task)
    target.make_tool_call(gold.name, requestor="assistant", **gold.arguments)
    env.set_state(None, None, messages)
    final = env.get_db_hash()
    if final == initial or final != target.get_db_hash():
        return None, "wrong_final_state"
    return {"id": task.id, "source": "teacher", "domain": domain, "split": task.id.split("-")[2],
            "messages": _agent_messages(env, messages), "tools": [t.openai_schema for t in env.get_tools()],
            "initial_hash": initial, "final_hash": final,
            "checks": {"kind": "complete", "reward": reward, "scenario_hash": scenario_hash(task)}}, None
