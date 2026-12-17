"""Trace encoding with assistant-only labels, and the training schedule and checkpoints."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import statistics
import time
from pathlib import Path

from smallagent.models import to_template_messages

IGNORE = -100


def _assistant_spans(messages: list[dict], tools, tokenizer) -> tuple[str, list[tuple[int, int]]] | None:
    """Rendered text and the character span of each assistant payload with its end-of-turn token."""
    def render(part, prompt=False):
        return tokenizer.apply_chat_template(part, tools=tools or None, tokenize=False, add_generation_prompt=prompt)

    messages = to_template_messages(messages)
    full = render(messages)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        head, upto = render(messages[:i], prompt=True), render(messages[:i + 1])
        if not (upto.startswith(head) and full.startswith(upto)):
            return None
        spans.append((len(head), len(upto.rstrip("\n"))))
    return full, spans


def encode_trace(row: dict, tokenizer, max_tokens: int = 4096) -> dict | None:
    """Token IDs with labels only on assistant payloads, their calls and end-of-turn tokens.

    None if the whole example exceeds max_tokens or a token straddles a payload boundary.
    """
    rendered = _assistant_spans(row["messages"], row["tools"], tokenizer)
    if rendered is None or not rendered[1]:
        return None
    text, spans = rendered
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    if len(ids) > max_tokens:
        return None
    labels = []
    for token, (a, b) in zip(ids, enc["offset_mapping"]):
        hit = next(((s, e) for s, e in spans if a < e and b > s), None)
        if hit is None:
            labels.append(IGNORE)
        elif hit[0] <= a and b <= hit[1]:
            labels.append(token)
        else:
            return None
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def pad_batch(examples: list[dict], pad_id: int) -> dict:
    """Right-pad to the longest example; padding has attention 0 and label -100."""
    width = max(len(e["input_ids"]) for e in examples)
    fill = {"input_ids": pad_id, "attention_mask": 0, "labels": IGNORE}
    return {k: [e[k] + [v] * (width - len(e[k])) for e in examples] for k, v in fill.items()}


def schedule(n_rows: int, epochs: int, accumulation: int, seed: int) -> list[list[int]]:
    """Row indices of every optimizer step; one seeded shuffle per epoch, short last group kept."""
    rng, steps = random.Random(seed), []
    for _ in range(epochs):
        order = list(range(n_rows))
        rng.shuffle(order)
        steps += [order[i:i + accumulation] for i in range(0, n_rows, accumulation)]
    return steps


def exposure(rows: list[dict], steps: list[list[int]]) -> dict:
    """Training exposure after these optimizer steps; repeated visits count each time."""
    seen = [i for step in steps for i in step]
    return {"unique_rows": len(set(seen)), "optimizer_steps": len(steps), "examples_seen": len(seen),
            "nonpadding_tokens_seen": sum(len(rows[i]["input_ids"]) for i in seen),
            "supervised_tokens_seen": sum(sum(t != IGNORE for t in rows[i]["labels"]) for i in seen)}


def lr_scale(step: int, warmup: int, total: int) -> float:
    """Learning-rate factor of zero-based optimizer step: linear warmup, then cosine to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def latest_checkpoint(root: Path, input_hash: str) -> tuple[Path, int] | None:
    """Newest complete checkpoint and its step; directories without complete.json are ignored."""
    found = []
    for marker in root.glob("step-*/complete.json"):
        info = json.loads(marker.read_text())
        found.append((info["step"], marker.parent, info["input_hash"]))
    if not found:
        return None
    step, path, saved = max(found, key=lambda f: f[0])
    if saved != input_hash:
        raise ValueError(f"{path} was trained on other data or another schedule; not resuming")
    return path, step


def save_checkpoint(root: Path, step: int, input_hash: str, save, keep: int = 2) -> Path:
    """Let save(dir) write into step-N.tmp, mark it complete, rename it, and keep the newest ones."""
    root.mkdir(parents=True, exist_ok=True)
    for old in root.glob("step-*.tmp"):
        shutil.rmtree(old)
    tmp, final = root / f"step-{step:05d}.tmp", root / f"step-{step:05d}"
    tmp.mkdir()
    save(tmp)
    (tmp / "complete.json").write_text(json.dumps({"step": step, "input_hash": input_hash}))
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    complete = sorted(p.parent for p in root.glob("step-*/complete.json") if p.parent.suffix != ".tmp")
    for old in complete[:-keep]:
        shutil.rmtree(old)
    return final


def input_hash(examples: list[dict], steps: list[list[int]], settings: dict) -> str:
    """Identity of a fit: the encoded rows, the visiting order and the hyperparameters."""
    h = hashlib.sha256()
    for e in examples:
        h.update(json.dumps([e["input_ids"], e["labels"]]).encode())
    h.update(json.dumps([steps, settings], sort_keys=True).encode())
    return h.hexdigest()


def choose_epochs(n_teacher: int, n_toolace: int, p90_teacher: float, p90_toolace: float,
                  accumulation: int, budget_hours: float) -> dict:
    """Three teacher-only epochs if both fits stay in budget, else two, else None (stop and ask).

    p90_*: p90 seconds per optimizer step on rows at that source's token cap.
    """
    per_epoch, mixed = math.ceil(n_teacher / accumulation), math.ceil((n_teacher + n_toolace) / accumulation)
    for epochs in (3, 2):
        seconds = (epochs * per_epoch + per_epoch) * p90_teacher + (mixed - per_epoch) * p90_toolace
        result = {"epochs": epochs, "steps": {"teacher-only": epochs * per_epoch, "mixed": mixed},
                  "hours": round(seconds * 1.2 / 3600, 4), "budget_hours": budget_hours}
        if result["hours"] <= budget_hours:
            return result
    return {**result, "epochs": None}


def example_loss(model, example: dict, device):
    """Summed next-token loss over labelled positions and their count.

    Only labelled positions go through the output layer: full logits of a 10,000-token trace
    over 151,936 tokens would not fit a T4.
    """
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    ids = torch.tensor([example["input_ids"]], device=device)
    target = torch.tensor(example["labels"][1:], device=device)
    at = (target != IGNORE).nonzero(as_tuple=True)[0]
    hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state[0, at]
    logits = base.lm_head(hidden).float()
    return torch.nn.functional.cross_entropy(logits, target[at], reduction="sum"), len(at)


def run_steps(model, examples: list[dict], steps: list[list[int]], cfg: dict, root: Path, input_hash: str,
              device, resume: bool = False, stop_after: int | None = None, hours: float | None = None) -> list[dict]:
    """Optimizer steps over the planned rows; returns one log record per finished step.

    Loss of a step is the mean over all its labelled tokens, as in Transformers' Trainer.
    """
    import torch

    cuda = device.type == "cuda"
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=cfg["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_scale(s, cfg["warmup_steps"], len(steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=2.0 ** 13)
    torch.manual_seed(cfg["seed"])
    log, t0 = [], time.monotonic()
    found = latest_checkpoint(root, input_hash) if resume else None
    if found:
        state = torch.load(found[0] / "state.pt", map_location="cpu", weights_only=True)
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(state["params"][n])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        log = state["log"]
        print(f"resumed from {found[0].name}", flush=True)

    def save(path: Path) -> None:
        torch.save({"params": {n: p.detach().cpu() for n, p in params.items()}, "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None, "log": log}, path / "state.pt")

    model.train()
    end = min(len(steps), stop_after or len(steps))
    for n in range(len(log), end):
        if cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        batch = [examples[i] for i in steps[n]]
        labelled = sum(t != IGNORE for e in batch for t in e["labels"][1:])
        loss_sum = 0.0
        for e in batch:
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                loss, _ = example_loss(model, e, device)
            scaler.scale(loss / labelled).backward()
            loss_sum += float(loss.detach())
        scaler.unscale_(opt)
        norm = float(torch.nn.utils.clip_grad_norm_(params.values(), cfg["max_grad_norm"]))
        lr, scale = opt.param_groups[0]["lr"], scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if cuda:
            torch.cuda.synchronize(device)
        log.append({"step": n + 1, "rows": steps[n], "loss": loss_sum / labelled, "lr": lr, "grad_norm": norm,
                    "skipped": scaler.get_scale() < scale, "s": round(time.perf_counter() - start, 3)})
        if not math.isfinite(log[-1]["loss"]):
            raise RuntimeError(f"loss is not finite at step {n + 1}")
        if (n + 1) % cfg.get("log_every", 4) == 0:
            print(json.dumps({k: log[-1][k] for k in ("step", "loss", "lr", "grad_norm", "skipped", "s")}), flush=True)
        due = hours is not None and time.monotonic() - t0 > hours * 3600
        if (n + 1) % cfg["checkpoint_every"] == 0 or n + 1 == len(steps) or due:
            save_checkpoint(root, n + 1, input_hash, save)
        if due:
            break
    return log


def mean_loss(model, examples: list[dict], device) -> float:
    """Validation loss per labelled token."""
    import torch

    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for e in examples:
            loss, n = example_loss(model, e, device)
            total, count = total + float(loss), count + n
    return total / count


def load_student(study: dict, device):
    """The student in NF4 with a fresh LoRA adapter, ready for gradient checkpointing."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    from smallagent.serve import use_efficient_attention

    use_efficient_attention()
    cfg, student = study["train"], study["revisions"]["student"]
    torch.manual_seed(cfg["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        student["repo"], revision=student["rev"], dtype=torch.float16, attn_implementation="sdpa",
        device_map={"": device.index}, low_cpu_mem_usage=True,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True,
                                               bnb_4bit_compute_dtype=torch.float16))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return get_peft_model(model, LoraConfig(  # frozen base; adapter weights are kept in FP32
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], bias="none",
        target_modules="all-linear", task_type="CAUSAL_LM"))


def encode_rows(rows: list[dict], tokenizer, study: dict) -> list[dict]:
    caps = {"teacher": study["data"]["teacher_max_tokens"], "toolace": study["caps"]["train_tokens"]}
    encoded = [encode_trace(r, tokenizer, caps[r["source"]]) for r in rows]
    bad = [r["id"] for r, e in zip(rows, encoded) if e is None]
    if bad:
        raise RuntimeError(f"rows cannot be encoded: {bad[:5]}")
    return encoded


def fit(study: dict, arm: str, epochs: int, out_dir: Path, resume: bool, hours: float | None = None) -> dict:
    """Train one adapter and record exposure and holdout losses in out/training.json."""
    import torch
    from transformers import AutoTokenizer

    from smallagent.data import read_jsonl
    from smallagent.paths import write_json

    cfg, student, device = study["train"], study["revisions"]["student"], torch.device("cuda", 0)
    tok = AutoTokenizer.from_pretrained(student["repo"], revision=student["rev"])
    teacher = read_jsonl(out_dir / "data" / "teacher.jsonl")
    toolace = read_jsonl(out_dir / "data" / "toolace.jsonl")
    rows = ([r for r in teacher if r["split"] == "train"] if arm == "teacher-only"
            else read_jsonl(out_dir / "data" / "mixed.jsonl"))
    examples = encode_rows(rows, tok, study)
    steps = schedule(len(examples), epochs, cfg["grad_accum"], cfg["seed"])
    digest = input_hash(examples, steps, {**cfg, "student": student, "arm": arm})
    model = load_student(study, device)
    root = out_dir / "checkpoints" / arm
    if not resume and latest_checkpoint(root, digest):
        raise SystemExit(f"{root} already holds checkpoints; pass --resume")
    log = run_steps(model, examples, steps, cfg, root, digest, device, resume=resume, hours=hours)
    write_json(out_dir / "logs" / f"train-{arm}.json", log)
    if len(log) < len(steps):
        print(f"paused after step {len(log)} of {len(steps)}; continue with --resume", flush=True)
        return {"paused_at": len(log)}
    model.save_pretrained(str(out_dir / "adapters" / arm))
    holdout = {"teacher": encode_rows([r for r in teacher if r["split"] == "holdout"], tok, study),
               "toolace": encode_rows([r for r in toolace if r["split"] == "holdout"], tok, study)}
    losses = {k: round(mean_loss(model, v, device), 5) for k, v in holdout.items()}
    with model.disable_adapter():
        base = {k: round(mean_loss(model, v, device), 5) for k, v in holdout.items()}
    path = out_dir / "training.json"
    training = json.loads(path.read_text()) if path.exists() else {}
    zero = {"epochs": 0, **{k: 0 for k in exposure(examples, [])}}
    for other in ("base", "teacher", "hosted"):
        training.setdefault(other, dict(zero))
    training["base"]["holdout_loss"] = base
    training[arm] = {"epochs": epochs, **exposure(examples, [r["rows"] for r in log]), "holdout_loss": losses,
                     "input_hash": digest, "skipped_steps": sum(r["skipped"] for r in log),
                     "final_train_loss": log[-1]["loss"], "train_hours": round(sum(r["s"] for r in log) / 3600, 3),
                     "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device))}
    write_json(path, training)
    print(json.dumps(training, indent=2))
    return training[arm]


def pilot_fit(study: dict, out_dir: Path, steps: int = 12) -> dict:
    """Time and memory of synthetic rows at both token caps, then a stop-and-resume check."""
    import torch

    from smallagent.paths import write_json

    cfg, device = study["train"], torch.device("cuda", 0)
    vocab, label_share = 150_000, 0.10
    result = {}
    for source, length in (("toolace", study["caps"]["train_tokens"]), ("teacher", study["data"]["teacher_max_tokens"])):
        rng = random.Random(cfg["seed"])
        rows = []
        for _ in range(steps * cfg["grad_accum"]):
            ids = [rng.randrange(1000, vocab) for _ in range(length)]
            cut = int(length * (1 - label_share))
            rows.append({"input_ids": ids, "labels": [IGNORE] * cut + ids[cut:]})
        model = load_student(study, device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.monotonic()
        try:
            log = run_steps(model, rows, schedule(len(rows), 1, cfg["grad_accum"], cfg["seed"]), cfg,
                            out_dir / "pilot-train" / source, "pilot", device)
            times = sorted(r["s"] for r in log[2:])
            result[source] = {"tokens": length, "labelled_share": label_share, "steps": len(log),
                              "median_s": statistics.median(times), "p90_s": times[math.ceil(0.9 * len(times)) - 1],
                              "skipped_steps": sum(r["skipped"] for r in log), "final_loss": log[-1]["loss"]}
        except torch.OutOfMemoryError as e:
            result[source] = {"tokens": length, "error": str(e)[:300]}
        result[source].update(wall_s=round(time.monotonic() - t0, 1),
                              peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)))
        result[source]["fits_14_gib"] = "error" not in result[source] and \
            result[source]["peak_vram_bytes"] < 14 * 2 ** 30
        print(json.dumps({source: result[source]}, indent=2), flush=True)
        del model
        torch.cuda.empty_cache()

    rng = random.Random(1)
    rows = [{"input_ids": ids, "labels": [IGNORE] * 128 + ids[128:]}
            for ids in ([rng.randrange(1000, vocab) for _ in range(256)] for _ in range(48))]
    plan, quick, logs = schedule(48, 1, 4, 101), {**cfg, "checkpoint_every": 4}, {}
    for name, kwargs in (("whole", {}), ("split", {"stop_after": 8}), ("split", {"resume": True})):
        if kwargs.get("resume"):  # the session died after step 8, with step 8's checkpoint incomplete
            (out_dir / "pilot-train" / "split" / "step-00008" / "complete.json").unlink()
        model = load_student(study, device)
        logs[name] = run_steps(model, rows, plan, quick, out_dir / "pilot-train" / name, "fixture", device, **kwargs)
        del model
        torch.cuda.empty_cache()
    pairs = list(zip(logs["whole"], logs["split"]))
    result["resume"] = {
        "same_steps_rows_lr": len(logs["whole"]) == len(logs["split"]) == len(plan) and all(
            (a["step"], a["rows"], a["lr"]) == (b["step"], b["rows"], b["lr"]) for a, b in pairs),
        "max_loss_difference": max(abs(a["loss"] - b["loss"]) for a, b in pairs)}
    result["resume"]["ok"] = result["resume"]["same_steps_rows_lr"] and result["resume"]["max_loss_difference"] < 1e-3
    path = out_dir / "pilot.json"
    pilot = json.loads(path.read_text()) if path.exists() else {}
    pilot["qlora"] = result
    write_json(path, pilot)
    shutil.rmtree(out_dir / "pilot-train")
    print(json.dumps(result, indent=2))
    return result
