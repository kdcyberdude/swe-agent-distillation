"""CPU checks for exclusive, concurrent and partial trace writes."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "orchestration"))
import phase_trace_v1 as trace


def test_all_concurrent_emitters_share_one_complete_rank_local_stream(tmp_path):
    path = tmp_path / "trace_rank_2.jsonl"
    with trace.PhaseTrace(path, 2) as writer:
        def emit_group(group):
            for index in range(100):
                writer.emit({"boundary": "backward_progress", "event": "phase_complete",
                             "group": group, "index": index, "monotonic_ns": time.monotonic_ns()})

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(emit_group, range(4)))
    raw = path.read_bytes()
    assert raw.endswith(b"\n")
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 400
    assert {(row["group"], row["index"]) for row in rows} == {
        (group, index) for group in range(4) for index in range(100)}
    assert {row["rank"] for row in rows} == {2}


def test_partial_write_fails_closed_and_never_claims_second_record(tmp_path, monkeypatch):
    path = tmp_path / "trace_rank_1.jsonl"
    real_write = os.write

    def partial_write(fd, data):
        count = real_write(fd, data[:7])
        return count

    with trace.PhaseTrace(path, 1) as writer:
        monkeypatch.setattr(trace.os, "write", partial_write)
        with pytest.raises(OSError, match="Short trace write"):
            writer.emit({"event": "adamw_complete", "monotonic_ns": 1})
        with pytest.raises(RuntimeError, match="failed"):
            writer.emit({"event": "export_complete", "monotonic_ns": 2})
    assert path.read_bytes() == b'{"event'


def test_exclusive_open_rejects_second_writer_and_validates_rows(tmp_path):
    path = tmp_path / "trace_rank_0.jsonl"
    with trace.PhaseTrace(path, 0) as writer:
        with pytest.raises(FileExistsError):
            trace.PhaseTrace(path, 0)
        with pytest.raises(ValueError, match="omit rank"):
            writer.emit({"rank": 5, "monotonic_ns": 1})
        with pytest.raises(ValueError, match="monotonic_ns"):
            writer.emit({"event": "no timestamp"})
    assert path.read_bytes() == b""


@pytest.mark.parametrize("rank", [True, False])
def test_bool_rank_is_rejected(tmp_path, rank):
    with pytest.raises(ValueError, match="rank IDs"):
        trace.PhaseTrace(tmp_path / "boolean_rank.jsonl", rank)
    assert not (tmp_path / "boolean_rank.jsonl").exists()
