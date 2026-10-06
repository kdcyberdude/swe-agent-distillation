"""Exclusive fsynced JSONL trace writer for a future versioned GPU probe.

All emitters on one rank must share this object. Never mix it with another
stream opened on the same path, including a legacy non-append stream.
"""

import json
import os
from pathlib import Path
import threading


class PhaseTrace:
    def __init__(self, path: Path, rank: int):
        if type(rank) is not int or not 0 <= rank < 6:
            raise ValueError("Expected one of six rank IDs")
        self.path = Path(path)
        self.rank = rank
        self._lock = threading.Lock()
        self._failed = False
        self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                           os.O_APPEND | os.O_CLOEXEC, 0o600)

    def emit(self, row: dict):
        if not isinstance(row, dict) or "rank" in row:
            raise ValueError("Trace row must omit rank; writer owns rank identity")
        if type(row.get("monotonic_ns")) is not int or row["monotonic_ns"] < 0:
            raise ValueError("Trace row needs a nonnegative monotonic_ns")
        record = (json.dumps({"rank": self.rank, **row}, sort_keys=True,
                             separators=(",", ":"), allow_nan=False) + "\n").encode()
        with self._lock:
            if self._fd is None or self._failed:
                raise RuntimeError("Trace writer is closed or failed")
            try:
                count = os.write(self._fd, record)
                if count != len(record):
                    raise OSError(f"Short trace write: {count}/{len(record)} bytes")
                os.fsync(self._fd)
            except BaseException:
                self._failed = True
                raise

    def close(self):
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
