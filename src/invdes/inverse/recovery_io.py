"""Isolated I/O helpers for recovering interrupted PWE checkpoints."""
import errno
import json
import math
import os
import tempfile
import time
from pathlib import Path


def atomic_json_retry(path, value, *, attempts=6, delay_seconds=0.25):
    """Write JSON through a unique sibling file; retry transient Windows sharing errors."""
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts <= 0:
        raise ValueError("attempts must be a positive integer")
    if isinstance(delay_seconds, bool) or not isinstance(delay_seconds, (int, float)):
        raise ValueError("delay_seconds must be finite and nonnegative")
    if not math.isfinite(delay_seconds) or delay_seconds < 0:
        raise ValueError("delay_seconds must be finite and nonnegative")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(temp_name)
    preserve_temp = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(attempts):
            try:
                os.replace(temporary, path)
                return
            except OSError as exc:
                # WinError 5/32 can be transient when an antivirus/indexer briefly
                # opens a file. POSIX EACCES/EBUSY are the comparable cases.
                transient = getattr(exc, "winerror", None) in (5, 32) or exc.errno in (errno.EACCES, errno.EBUSY)
                if not transient or attempt + 1 == attempts:
                    preserve_temp = True
                    exc.recovery_temp_path = str(temporary)
                    raise
                time.sleep(delay_seconds * (attempt + 1))
    finally:
        if not preserve_temp:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def checkpoint_candidates(source):
    """Return original and interrupted temporary records, without modifying either."""
    source = Path(source)
    candidates = []
    for candidate in (source, source.with_suffix(source.suffix + ".tmp")):
        if candidate.is_file():
            try:
                record = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            candidates.append((candidate, record))
    return candidates


def checkpoint_sources(directory):
    """Return sorted canonical JSON paths, including orphan ``*.json.tmp`` files.

    Returned paths always use the canonical ``.json`` name expected by callers;
    this function only discovers files and never renames or edits them.
    """
    directory = Path(directory)
    sources = {p for p in directory.glob("*.json") if p.is_file()}
    for temporary in directory.glob("*.json.tmp"):
        if temporary.is_file():
            sources.add(temporary.with_suffix(""))
    return sorted(sources)
