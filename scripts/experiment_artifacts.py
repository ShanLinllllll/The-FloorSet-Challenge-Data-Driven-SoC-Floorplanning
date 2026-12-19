"""File hashes and exclusive output directories for comparisons."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def comparison_output(requested=None, root=ROOT):
    """Reserve an empty directory before loading models or producing any plots."""
    root = Path(root)
    if requested is None:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
        output = (
            root / "outputs/comparisons" / f"{stamp}_{uuid.uuid4().hex[:8]}" / "validation.json"
        )
    else:
        output = root / requested
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / ".comparison.lock"
    try:
        stream = lock.open("x", encoding="utf-8")
    except FileExistsError:
        raise FileExistsError(
            f"Comparison directory is already reserved: {output.parent}"
        ) from None
    try:
        with stream:
            stream.write(json.dumps({"pid": os.getpid(), "output": output.name}))
        if any(path != lock for path in output.parent.iterdir()):
            raise FileExistsError(
                f"Comparison directory is not empty: {output.parent}. Use a new --output directory."
            )
        yield output
    finally:
        lock.unlink()


def write_new_json(path, value):
    # Exclusive creation also protects against an external writer during a run.
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
