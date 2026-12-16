"""Run notebook stages on Kaggle from the Pi with the official Kaggle CLI.

    python -m smallagent.kaggle_push run --slug smallagent-pilot --stage pilot --args "..." \
        [--gpu] [--input smallagent-doctor ...] [--timeout SECONDS] [--commit HASH]
    python -m smallagent.kaggle_push status --slug smallagent-pilot
    python -m smallagent.kaggle_push fetch --slug smallagent-pilot --dest results/t4-pilot

The CLI reads the API token from ~/.kaggle/kaggle.json, which only he places; this module never
reads, prints or passes the token.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
USER = "arrydauror"
KAGGLE = str(REPO / ".tools" / "bin" / "kaggle")
PARAMS = ("COMMIT", "STAGE", "ARGS", "INPUTS", "SETUP_ONLY")


def render_notebook(template: dict, params: dict) -> dict:
    """Copy of the stage notebook with cell 1 replaced by these exact parameters."""
    unknown = set(params) - set(PARAMS)
    if unknown:
        raise KeyError(f"unknown notebook parameters: {sorted(unknown)}")
    lines = ["# Cell 1: parameters for this run (written by smallagent.kaggle_push).\n"]
    lines += [f"{k} = {params[k]!r}\n" for k in PARAMS]
    nb = json.loads(json.dumps(template))
    nb["cells"][0]["source"] = lines
    return nb


def kernel_metadata(user: str, slug: str, gpu: bool, kernel_sources: list[str] | None = None,
                    dataset_sources: list[str] | None = None) -> dict:
    """kernel-metadata.json for a private notebook with internet; GPU means T4 x2."""
    return {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true" if gpu else "false",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4" if gpu else "",
        "dataset_sources": list(dataset_sources or []),
        "competition_sources": [],
        "kernel_sources": list(kernel_sources or []),
        "model_sources": [],
    }


def _kaggle(*args: str) -> str:
    done = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    out = (done.stdout + done.stderr).strip()
    if done.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed: {out}")
    return out


def _head_commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()


def cmd_run(a) -> None:
    template = json.loads((REPO / "notebooks" / "stage.ipynb").read_text())
    params = {"COMMIT": a.commit or _head_commit(), "STAGE": a.stage, "ARGS": a.args,
              "INPUTS": a.input, "SETUP_ONLY": a.setup_only}
    with tempfile.TemporaryDirectory() as d:
        Path(d, f"{a.slug}.ipynb").write_text(json.dumps(render_notebook(template, params), indent=1))
        md = kernel_metadata(USER, a.slug, a.gpu, [f"{USER}/{s}" for s in a.input])
        Path(d, "kernel-metadata.json").write_text(json.dumps(md, indent=2))
        args = ["kernels", "push", "-p", d]
        if a.gpu:
            args += ["--accelerator", "NvidiaTeslaT4"]
        if a.timeout:
            args += ["-t", str(a.timeout)]
        print(_kaggle(*args))
    print(json.dumps({"slug": a.slug, **params}))


def cmd_status(a) -> None:
    print(_kaggle("kernels", "status", f"{USER}/{a.slug}"))


def cmd_fetch(a) -> None:
    Path(a.dest).mkdir(parents=True, exist_ok=True)
    print(_kaggle("kernels", "output", f"{USER}/{a.slug}", "-p", a.dest))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="smallagent.kaggle_push")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--slug", required=True)
    r.add_argument("--stage", required=True)
    r.add_argument("--args", default="")
    r.add_argument("--gpu", action="store_true")
    r.add_argument("--input", action="append", default=[])
    r.add_argument("--timeout", type=int, default=0)
    r.add_argument("--commit", default="")
    r.add_argument("--setup-only", action="store_true")
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("status")
    s.add_argument("--slug", required=True)
    s.set_defaults(func=cmd_status)
    f = sub.add_parser("fetch")
    f.add_argument("--slug", required=True)
    f.add_argument("--dest", required=True)
    f.set_defaults(func=cmd_fetch)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main(sys.argv[1:])
