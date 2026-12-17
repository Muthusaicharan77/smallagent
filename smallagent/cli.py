"""Command line entry point: `python -m smallagent.cli <stage> [options]`.

Stages that need the benchmark harness, torch or model weights import their modules lazily, so
the Pi can run the pure stages (replay, report, demo) without those packages.
"""
import argparse
import json
import os
import platform
import sys
from pathlib import Path

from smallagent.paths import out_root, write_json

REPO = Path(__file__).resolve().parent.parent
PANEL = REPO / "results" / "panel.json"


def load_study() -> dict:
    """The frozen study configuration: revisions, caps, seeds, arms and budget."""
    with open(REPO / "configs" / "study.json", encoding="utf-8") as f:
        return json.load(f)


def cmd_replay(args) -> None:
    from smallagent.report import replay_results

    with open(args.input, encoding="utf-8") as f:
        results = json.load(f)
    summary = replay_results(results, n=args.trials)
    write_json(out_root() / "replay.json", summary)
    print(json.dumps(summary, indent=2))


def _meminfo_gib() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            kb = int(next(l for l in f if l.startswith("MemTotal")).split()[1])
        return round(kb / 2**20, 2)
    except (OSError, StopIteration, ValueError):
        return None


def cmd_doctor(args) -> None:
    info = {
        "target": args.target,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.platform(),
        "ram_gib": _meminfo_gib(),
        "cpus": os.cpu_count(),
    }
    if args.target != "pi":
        from smallagent import remote

        info.update(remote.doctor(args.target, compile_locks=args.compile_locks))
        info["locks_copied"] = remote.copy_locks(REPO / "deps", out_root())
    name = "platform.json" if args.target == "pi" else "doctor.json"
    write_json(out_root() / name, info)
    print(json.dumps(info, indent=2))


def cmd_selftest(args) -> None:
    """Run the whole unittest suite here and keep its output in the output root."""
    import io
    import unittest

    stream = io.StringIO()
    sys.path.insert(0, str(REPO))
    suite = unittest.defaultTestLoader.discover(str(REPO / "tests"))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out_root() / "selftest.txt").parent.mkdir(parents=True, exist_ok=True)
    (out_root() / "selftest.txt").write_text(stream.getvalue())
    print(stream.getvalue()[-2000:])
    if not result.wasSuccessful():
        raise SystemExit(1)


def cmd_batchcheck(args) -> None:
    """Greedy outputs batched vs single on this GPU; a mismatch is a result, not a failure."""
    from smallagent.serve import check_batched_equals_single

    result = check_batched_equals_single(device=0)
    write_json(out_root() / "batching_check.json", result)
    print(json.dumps(result, indent=2))


def cmd_pilot(args) -> None:
    from smallagent.pilot import run_pilot

    window = args.batch_window_ms if args.concurrency > 1 else 0
    result = run_pilot(args.concurrency, window, args.prefix_slots, args.engine, args.repeats)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


def cmd_data(args) -> None:
    from smallagent import data

    if args.source == "toolace":
        data.build_toolace(load_study(), out_root() / "data")
    elif args.source == "mixed":
        data.build_mixed(out_root() / "data")
    else:
        from smallagent.teacher import build_teacher

        window = args.batch_window_ms if args.concurrency > 1 else 0
        build_teacher(load_study(), out_root() / "data", args.pilot, args.hours, args.concurrency, window,
                      args.prefix_slots, args.guided)


def cmd_train(args) -> None:
    from smallagent import train

    if args.pilot:
        train.pilot_fit(load_study(), out_root())
    elif not (args.arm and args.epochs):
        raise SystemExit("train needs --arm and --epochs, or --pilot")
    else:
        train.fit(load_study(), args.arm, args.epochs, out_root(), args.resume, args.hours)


def cmd_panel(args) -> None:
    from smallagent.evaluate import freeze_panel

    if PANEL.exists():
        raise SystemExit(f"{PANEL} is already frozen")
    write_json(PANEL, freeze_panel(load_study()))
    print(PANEL.read_text())


def cmd_evaluate(args) -> None:
    from smallagent.evaluate import evaluate

    evaluate(load_study(), args.arm, args.hours, PANEL)


def cmd_report(args) -> None:
    from smallagent.report import write_report

    print(json.dumps(write_report(Path(args.runs), PANEL, Path(args.dest)), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="smallagent")
    sub = p.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("replay", help="recompute pass^k from a published tau2 results file")
    r.add_argument("--input", required=True)
    r.add_argument("--trials", type=int, default=4)
    r.set_defaults(func=cmd_replay)
    d = sub.add_parser("doctor", help="record platform, versions and devices")
    d.add_argument("--target", choices=["pi", "kaggle", "colab"], required=True)
    d.add_argument("--compile-locks", action="store_true")
    d.set_defaults(func=cmd_doctor)
    sub.add_parser("selftest", help="run the unittest suite").set_defaults(func=cmd_selftest)
    sub.add_parser("batchcheck", help="greedy batched vs single outputs").set_defaults(func=cmd_batchcheck)
    t = sub.add_parser("pilot", help="12 timed local episodes on two GPUs")
    t.add_argument("--concurrency", type=int, default=1)
    t.add_argument("--batch-window-ms", type=int, default=50)
    t.add_argument("--prefix-slots", type=int, default=0)
    t.add_argument("--engine", choices=["transformers", "vllm"], default="transformers")
    t.add_argument("--repeats", type=int, default=1, help="seeds per task, for steadier throughput")
    t.set_defaults(func=cmd_pilot)
    a = sub.add_parser("data", help="build training data")
    a.add_argument("--source", choices=["toolace", "teacher", "mixed"], required=True)
    a.add_argument("--pilot", action="store_true", help="30 training and 10 holdout candidates per domain")
    a.add_argument("--hours", type=float, default=8.0, help="start no new attempt after this many hours")
    a.add_argument("--concurrency", type=int, default=1)
    a.add_argument("--batch-window-ms", type=int, default=50)
    a.add_argument("--prefix-slots", type=int, default=0)
    a.add_argument("--guided", action="store_true", help="teacher gets extra working instructions")
    a.set_defaults(func=cmd_data)
    f = sub.add_parser("train", help="fit one adapter on one GPU")
    f.add_argument("--arm", choices=["teacher-only", "mixed"])
    f.add_argument("--epochs", type=int)
    f.add_argument("--pilot", action="store_true", help="time and memory at the token cap, and a resume check")
    f.add_argument("--resume", action="store_true")
    f.add_argument("--hours", type=float, default=8.5, help="save a checkpoint and pause after this many hours")
    f.set_defaults(func=cmd_train)
    sub.add_parser("panel", help="freeze the evaluation panel").set_defaults(func=cmd_panel)
    e = sub.add_parser("evaluate", help="run one arm on the frozen panel, resumable")
    e.add_argument("--arm", choices=["base", "teacher-only", "teacher"], required=True)
    e.add_argument("--hours", type=float, default=8.5, help="start no new episode after this many hours")
    e.set_defaults(func=cmd_evaluate)
    o = sub.add_parser("report", help="score saved episodes")
    o.add_argument("--runs", required=True)
    o.add_argument("--dest", default="results/t8-evaluation")
    o.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
