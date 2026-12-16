"""Output locations and crash-safe file writes."""
import json
import os
from pathlib import Path


def out_root() -> Path:
    """Root of generated outputs: $SMALLAGENT_OUT, else ./out."""
    return Path(os.environ.get("SMALLAGENT_OUT", "out"))


def write_json(path: Path, obj) -> None:
    """Write JSON atomically: a *.tmp sibling is written, flushed to disk, then renamed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
