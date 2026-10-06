"""Scoped, idempotent Docker reconciliation for one REAL5 attempt.

Only the runner's two exact /workspace bind sources establish ownership. A
caller must run this after its runner has exited or been killed.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import time


_ID = re.compile(r"[0-9a-f]{64}\Z")
_TASK_NAME = re.compile(r"(?:agent|verify)-\d+-fastapi_14301\Z")


class AttemptDockerCleanup:
    def __init__(self, command=None, monotonic=time.monotonic, max_seconds=120):
        self.command = command or self._command
        self.monotonic = monotonic
        self.max_seconds = max_seconds
        self.deadline = None

    def _command(self, argv):
        return subprocess.check_output(
            argv, text=True, timeout=min(30, max(0.001, self.deadline - self.monotonic())))

    def _run(self, argv):
        if self.monotonic() >= self.deadline:
            raise TimeoutError("Docker cleanup deadline exceeded")
        result = self.command(argv)
        if self.monotonic() >= self.deadline:
            raise TimeoutError("Docker cleanup deadline exceeded")
        return result

    def _inventory(self, run_dir):
        ids = [line.strip() for line in self._run(["docker", "ps", "-aq", "--no-trunc"]).splitlines()
               if line.strip()]
        if len(ids) != len(set(ids)) or any(not _ID.fullmatch(cid) for cid in ids):
            raise ValueError("Docker inventory ambiguous")
        if not ids:
            return set(), set()
        items = json.loads(self._run(["docker", "inspect", *ids]))
        if (not isinstance(items, list) or len(items) != len(ids) or
                len({x.get("Id") for x in items}) != len(ids) or
                {x.get("Id") for x in items} != set(ids)):
            raise ValueError("Docker inspect inventory incomplete")
        expected = {run_dir / "workspace", run_dir / "verification" / "workspace"}
        owned = []
        for item in items:
            mounts = item.get("Mounts")
            if not isinstance(mounts, list):
                raise ValueError("Docker mounts missing")
            sources = []
            for mount in mounts:
                if mount.get("Type") != "bind":
                    continue
                source = mount.get("Source")
                if not isinstance(source, str) or not source.startswith("/"):
                    raise ValueError("Docker mount source ambiguous")
                sources.append(Path(source).resolve())
            name = str(item.get("Name", "")).lstrip("/")
            matches = [m for m in mounts if m.get("Type") == "bind" and
                       m.get("Destination") == "/workspace" and
                       isinstance(m.get("Source"), str) and
                       Path(m["Source"]).resolve() in expected]
            if len(matches) > 1:
                raise ValueError("multiple attempt workspace mounts")
            if matches:
                owned.append(item["Id"])
            elif _TASK_NAME.fullmatch(name) and any(run_dir == p or run_dir in p.parents for p in sources):
                raise ValueError("task container has ambiguous attempt mount")
        return set(ids), set(owned)

    def _inventory_with_one_retry(self, run_dir):
        try:
            return self._inventory(run_dir)
        except (subprocess.CalledProcessError, ValueError, KeyError):
            return self._inventory(run_dir)

    def _observe(self, run_dir, original, cid):
        """One retry for a list/inspect race; a missing known ID needs confirmation."""
        all_ids, owned = self._inventory_with_one_retry(run_dir)
        if owned - original:
            raise ValueError("new attempt container appeared during cleanup")
        if cid in all_ids and cid not in owned:
            raise ValueError("owned Docker identity changed")
        if cid not in all_ids:
            # A complete second inventory distinguishes --rm from a transient listing.
            all_ids, owned = self._inventory_with_one_retry(run_dir)
            if owned - original or cid in all_ids:
                raise ValueError("Docker disappearance not confirmed")
        return cid in owned

    def __call__(self, run_dir):
        run_dir = Path(run_dir).resolve()
        if not re.fullmatch(r"attempt_\d{2}_seed_\d+", run_dir.name):
            raise ValueError("exact attempt directory required")
        self.deadline = self.monotonic() + self.max_seconds
        _, original = self._inventory_with_one_retry(run_dir)
        before = sorted(original)
        stopped = []
        removed = []
        auto_removed = []
        vanished_before_stop = []
        vanished_during_stop = []
        vanished_during_rm = []
        for cid in before:
            if not self._observe(run_dir, original, cid):
                vanished_before_stop.append(cid)
                continue
            try:
                self._run(["docker", "stop", "-t", "10", cid])
            except subprocess.CalledProcessError:
                if self._observe(run_dir, original, cid):
                    raise
                vanished_during_stop.append(cid)
                continue
            stopped.append(cid)
            if not self._observe(run_dir, original, cid):
                # The runner passes --rm; a successful stop removes that ID.
                auto_removed.append(cid)
                continue
            try:
                self._run(["docker", "rm", cid])
            except subprocess.CalledProcessError:
                if self._observe(run_dir, original, cid):
                    raise
                vanished_during_rm.append(cid)
                continue
            removed.append(cid)
        all_ids, remaining = self._inventory_with_one_retry(run_dir)
        if (all_ids & original) - remaining:
            raise ValueError("owned Docker identity changed")
        if remaining:
            raise ValueError("owned Docker container remains")
        return {"reconciled": True, "owned_before": before, "stopped": stopped,
                "removed": removed, "auto_removed": auto_removed,
                "vanished_before_stop": vanished_before_stop,
                "vanished_during_stop": vanished_during_stop,
                "vanished_during_rm": vanished_during_rm,
                "owned_after": sorted(remaining)}
