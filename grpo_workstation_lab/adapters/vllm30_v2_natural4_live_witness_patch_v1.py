"""CPU-only pinned patch template for the next live pre-attestor.

No NATURAL4 launcher or service is implied. The parent must bind new unit,
artifact, actor, and source pins before rendering a runnable witness.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


SOURCE = Path(__file__).resolve().parent / "vllm30_v2_natural3_live_witness_v1.py"
SOURCE_SHA256 = "3aa076db2575b1a907c4d9f110bbb65c769ce0a2e08f8677cbadcf0754f46ff1"


def render_clock_fix() -> str:
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("frozen NATURAL3 witness source changed")
    source = raw.decode()
    old = "    boot_ns = time.time_ns() - time.clock_gettime_ns(time.CLOCK_BOOTTIME)\n"
    old += '    hz = os.sysconf("SC_CLK_TCK")\n'
    old += '    processes = {}\n'
    old += '    for pid in members:\n'
    old += '        row = _process(pid, Path("/proc"))\n'
    old += '        row["start_time_ns"] = boot_ns + row["start_ticks"] * 1_000_000_000 // hz\n'
    new = '    from vllm30_v2_natural4_boot_clock_v1 import process_start_epoch_ns\n'
    new += '    wall_ns = time.time_ns()\n'
    new += '    boottime_ns = time.clock_gettime_ns(7)\n'
    new += '    hz = os.sysconf("SC_CLK_TCK")\n'
    new += '    processes = {}\n'
    new += '    for pid in members:\n'
    new += '        row = _process(pid, Path("/proc"))\n'
    new += '        row["start_time_ns"] = process_start_epoch_ns(\n'
    new += '            row["start_ticks"], wall_ns=wall_ns, boottime_ns=boottime_ns, hz=hz)\n'
    if source.count(old) != 1:
        raise ValueError("NATURAL3 boot-time insertion differs")
    source = source.replace(old, new)
    compile(source, str(SOURCE), "exec")
    return source
