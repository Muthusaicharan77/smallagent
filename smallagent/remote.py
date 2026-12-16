"""Remote (Kaggle / Colab) environment report for `smallagent.cli doctor`."""
from __future__ import annotations

import importlib.metadata as md
import shutil
import subprocess

PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "litellm", "tau2")


def _version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def doctor(target: str, compile_locks: bool = False) -> dict:
    """Versions, CUDA devices and driver, free disk; runs one CUDA tensor op when a GPU exists.

    compile_locks is accepted for the record only: setup_remote.sh compiles missing locks.
    """
    info: dict = {"packages": {p: _version(p) for p in PACKAGES}, "compile_locks": compile_locks}
    info["disk_free_gib"] = round(shutil.disk_usage("/").free / 2**30, 1)
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()
        info["gpus"] = smi
    except (OSError, subprocess.CalledProcessError):
        info["gpus"] = []
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            x = torch.ones(1024, device="cuda")
            info["cuda_op"] = float((x * 2).sum().item())
            info["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        info["torch_cuda"] = None
    return info


def copy_locks(deps_dir, out_dir) -> list[str]:
    """Copy compiled *.lock files into <out_dir>/locks so they survive the session."""
    from pathlib import Path

    dest = Path(out_dir) / "locks"
    dest.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in Path(deps_dir).glob("*.lock"))
    for name in names:
        shutil.copyfile(Path(deps_dir) / name, dest / name)
    return names
