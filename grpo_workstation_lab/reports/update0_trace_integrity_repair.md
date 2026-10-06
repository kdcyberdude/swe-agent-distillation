# UPDATE0 trace integrity: CPU investigation and future writer

**Finding:** the six UPDATE0 trace files contain valid inherited forward/backward/recompute records and `trace_complete`, followed by exactly one malformed final fragment each. None contains a parseable UPDATE0 aggregate-audit, AdamW, export, post-update-score or reload marker. The UPDATE0 six-rank result receipts can establish the declared synthetic update mechanics independently, but these trace files cannot establish update-phase progress timing. This report does not change the frozen UPDATE0 or CKPTBACK0 run or authorize another GPU job.

## Confirmed source and artifact mechanism

`adapters/qat_attention_1025_ckpt_back_probe_v1.py:247-251` opens each `trace_rank_N.jsonl` once with Python mode `"x"` and keeps that non-append handle open through `base.run`. Its `emit` flushes after each write, but the handle retains its own file offset. `adapters/qat_attention_1025_ckpt_update_probe_v1.py:86-91` separately opens the **same path** with mode `"a"` for each update marker. UPDATE0 calls these marker writes while the inherited handle is still live inside its gradient-audit callback (`:135,155,179,187,212`). Subsequent inherited hook records and `trace_complete` write at the old offset, overwriting appended bytes. This source-level offset collision is confirmed; there is no evidence of cross-rank file sharing because each rank has a distinct path.

Read-only command `/usr/bin/python3 - <<'PY'` parsing each saved `experiments/Q0A1025CKPTUPDATE0/trace_rank_{0..5}.jsonl` as JSONL found **2,686 lines and one invalid final line on every rank**. The last valid line is `trace_complete`; the invalid line is a suffix such as `, "monotonic_ns": 34125407956274}\n` (rank 0, 34 bytes). All six traces have `before_backward` at line 703 and `after_backward` at line 1,284, with no parseable named update markers. The invalid suffix's timestamp precedes `trace_complete` despite its later file position, consistent with an earlier append whose prefix was overwritten. Exact suffix identity cannot be recovered from the surviving bytes. File SHA256 by rank 0–5: `ea5fb0f219a76c21dceeadc4ef4f89fbe6b95f1ce4f8fa827940ea6d3441a3d9`, `81ace57a3b053243a18854dee4bf1582d652d03afb072b6abfe357c4bdbaa7f0`, `4489a8736113f49ba9173ea3a38d2255a20e4b5fe3e3ab3875721f9a45f52e58`, `d377279dd3140bc387ff6cc878849409dd8f2d3123c94604913bfca15a569d73`, `2653d0a894534748db03e742e0208a1448b116aba50d42d7deb3de754dcc12a2`, `da939b014dec7f0e9a6381d8f0b2ad3d51715b01e7c99265f7d4a7bbfb4c789d`.

Reproduce the saved-line count read only from the project root:

```sh
/usr/bin/python3 - <<'PY'
import json
from pathlib import Path
root = Path('grpo_workstation_lab/experiments/Q0A1025CKPTUPDATE0')
for rank in range(6):
    lines = (root / f'trace_rank_{rank}.jsonl').read_bytes().splitlines()
    valid, bad = [], []
    for number, line in enumerate(lines, 1):
        try: valid.append((number, json.loads(line)))
        except json.JSONDecodeError: bad.append((number, line))
    update = [row for _, row in valid if row.get('event') in {
        'aggregate_gradient_audit_complete', 'adamw_scheduler_step_complete',
        'export_complete', 'post_update_score_complete', 'reload_verified'}]
    print(rank, len(lines), len(bad), valid[-1][1].get('event'), len(update), bad[-1][1])
PY
```

A bounded CPU reproduction used a temporary file with the same sequence: open `"x"`, write/flush one record, open `"a"`, write/flush a longer marker, then write/flush a shorter record through the original handle. It produced the shorter inherited record followed by a malformed suffix of the appended marker. This is a deterministic explanation of the observed shape, though the exact order and count of overwritten UPDATE0 marker bytes cannot be reconstructed. `orchestration/stack_monitor.py:37-59` currently skips every JSON decode error as if it were an in-progress append; it did not make the malformed saved line an explicit integrity failure.

## New CPU-only writer for a future version

`orchestration/phase_trace_v1.py` provides one exclusive `PhaseTrace(path, rank)` handle per rank. Every inherited layer/recompute callback and every update-phase callback must call that **same object**. It serializes thread callers with a lock, writes each compact JSON record with one `os.write` on an `O_EXCL|O_APPEND` descriptor, and `fsync`s before returning. It refuses an existing path, malformed rank/timestamp input, a short write and any later write after failure. Short-write failure can leave a partial final record; the caller must save an exception receipt and stop. This is a writer mechanism, not a retrofit of saved UPDATE0 files.

`tests/test_phase_trace_v1.py` checks 400 concurrent emissions from four threads yield 400 complete, unique, rank-correct JSON records; it simulates a seven-byte `os.write` and verifies the writer raises and cannot report a later record; it checks exclusive open and row validation. CPU command `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_phase_trace_v1.py` passed **3/3** in 2.05 seconds. No GPU, Docker, model weights or service was used.

## Exact integration proposal, requiring a fresh versioned package

1. Clone the frozen CKPTBACK0 wrapper into a new versioned source. Replace `with (OUTPUT / f"trace_rank_{rank}.jsonl").open("x") as trace` with `with PhaseTrace(OUTPUT / f"trace_rank_{rank}.jsonl", rank) as trace`; replace the inherited `emit` body with `trace.emit(row)`. Keep every existing hook and phase marker, the 30/120/900-second controls, and first-exception-before-teardown capture.
2. Pass that **same `emit` callback** into the versioned update audit callback. Replace UPDATE0's separate `trace(rank,event)` `open("a")` calls with `emit({"boundary":"backward_progress","event":event,"monotonic_ns":time.monotonic_ns()})`. Use an explicit callback parameter from the versioned backward wrapper rather than a hidden second file handle. All post-update marker writes must occur before `trace_complete` and must be durable before the callback returns.
3. Version the exact-unit monitor/parser with the new unit/command/manifest pins. A complete malformed JSONL line, nonfinal incomplete line, missing expected phase marker, writer exception or rank identity mismatch must fail the prospective trace-integrity gate; it must not be silently skipped. The monitor may tolerate only the final unterminated line while a rank is actively writing, then require a complete valid terminal trace before claiming success. Pin source hashes, test concurrent writer and synthetic short-write/monitor behavior, obtain independent review, then let the parent decide whether any GPU retry is warranted.

**Limits:** CPU tests do not prove FSDP hook ordering, GPU-phase timing, filesystem behavior under actual pressure, or a future monitor's exact invocation binding. The prior run's saved malformed bytes cannot be repaired into missing markers. The CKPTBACK0 review's separate finding that LoRA-B gradient hooks emitted no runtime markers also remains; use real layer/recompute and explicit phase completion markers for stall progress.
