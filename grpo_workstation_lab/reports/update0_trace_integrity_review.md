# Independent CPU review: future trace-integrity repair

**Verdict: PASS for the standalone CPU writer mechanism; NOT READY for a GPU validation.** No versioned adapter or monitor integrates this helper yet. The six frozen UPDATE0 traces remain malformed and their update markers remain lost. This review did not run a GPU, Docker container, HTTP request or service action, and did not modify implementation or shared state.

## Exact reviewed bytes and checks

| File | SHA256 |
| --- | --- |
| `reports/update0_trace_integrity_repair.md` | `9205634203ce44ddbe31cc814391941daf8c5540f099589fddcf5bf9e4da05c5` |
| `orchestration/phase_trace_v1.py` | `14656ff2e017e4c135e68f4306490202fcf3ecc9ed142637d0435953df61e18a` |
| `tests/test_phase_trace_v1.py` | `18ca16a3d826b88638f21b9735032e769ce7a922bdfed5c82ab99d5f8e5b0a06` |

I independently ran `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_phase_trace_v1.py`: **3 passed in 2.05 seconds**. The tests exercise 400 emissions from four threads, exclusive open, rank/timestamp validation, a simulated seven-byte short write, and refusal to write after the short-write failure. I also recomputed all six UPDATE0 trace SHA256 values from the repair report; they match the saved artifacts. These CPU checks do not test FSDP callback order, pressure during a GPU run, or a future monitor.

## Reproduction and mechanism

On an isolated `tempfile.TemporaryDirectory()` path, I opened a trace in Python mode `"x"`, wrote and flushed an initial record, opened the same path in `"a"` to write a longer update marker, then wrote and flushed `trace_complete` through the original still-open fixed-offset handle. The resulting bytes ended:

```text
{"event":"initial"}
{"event":"trace_complete"}
t_audit_complete","monotonic_ns":123}
```

The last newline-terminated line fails `json.loads`, exactly the **shape** seen in UPDATE0: 2,686 lines/rank, one malformed final suffix/rank, valid `trace_complete`, and no parseable aggregate-audit/AdamW/export/score/reload marker. The source path explains it: the inherited backward wrapper opens `trace_rank_N.jsonl` once with `open("x")` and retains its offset (`adapters/qat_attention_1025_ckpt_back_probe_v1.py:247-251`), while UPDATE0's `trace()` opens the same path separately with `open("a")` inside the inherited gradient-audit callback (`adapters/qat_attention_1025_ckpt_update_probe_v1.py:86-91,128-213`). Later inherited writes can overwrite the appended marker. This is rank-local; it does not require cross-rank file sharing. The reproduction does not recover the exact bytes or ordering of every overwritten live marker.

## Writer behavior and limits

`PhaseTrace(path, rank)` opens one descriptor with `O_WRONLY|O_CREAT|O_EXCL|O_APPEND|O_CLOEXEC` and mode `0600`, rejecting an existing pathname. `emit` inserts the writer's rank, requires a nonnegative integer monotonic timestamp, JSON-encodes with nonfinite values prohibited, holds a thread lock, makes one `os.write`, requires the exact byte count, then `fsync`s before return. An I/O error or short write poisons this instance; later `emit` raises. These are sensible fail-closed mechanics **if every emitter uses this one object**. `O_EXCL` prevents another exclusive creator, but it does not prevent a legacy `open("a")` on an already-created file; integration must remove all such writes. A short write may leave a partial final line, and only a stricter parser/terminal gate can identify it. `fsync` on the file does not separately fsync the new directory entry; power-loss durability of newly created file names is not proven. Per-record `fsync` across thousands of six-rank hook events may add material latency, so measure its cost as part of any future diagnostic.

One small input-validation defect remains: `isinstance(rank, int)` accepts `True` and `False` as rank IDs because `bool` subclasses `int`. Before calling the constructor's rank check fully strict, require `type(rank) is int` and add a boolean-rank test. Current callers pass integer `LOCAL_RANK`, so this defect did not cause UPDATE0 corruption; it is a must-fix for the claimed six-rank-only helper contract in a new package. Serialization/validation errors before the lock do not poison the writer because no bytes were written; the surrounding probe must treat such an exception as terminal and save its first-exception receipt.

## Integration gate for a new versioned experiment

`rg -n 'PhaseTrace|phase_trace_v1|trace\.emit\(' grpo_workstation_lab/adapters grpo_workstation_lab/orchestration` currently finds the helper only; **no adapter imports or calls it**. The repair document correctly proposes replacing **both** ends: the inherited backward wrapper's `open("x")`/`trace.write` must become one `PhaseTrace`/`emit`, and the UPDATE0 wrapper's `trace(rank,event)`/`open("a")` must be removed in favor of the same callback passed into its audit/update hook. A patch to only one end would recreate two writers. The integration patch does not yet exist, so its actual replacement cannot be certified by this review.

For GPU admission, require a fresh source/manifest/artifact root and exact-unit monitor, with source hashes frozen after: (1) every inherited layer/recompute/phase hook and every aggregate-audit, AdamW, export, score and reload marker calls the **same rank-local writer object**; (2) static search and focused tests prove no other writer opens that trace path; (3) exactly one of each expected update marker survives before `trace_complete` on a CPU integration fixture, with valid JSONL, ordered monotonic timestamps, rank IDs and a complete terminal newline; (4) injected short write and malformed complete line produce durable first-exception/monitor failure before any success receipt, while only an actively written final unterminated line is temporarily tolerated; (5) the versioned monitor binds exact unit/launch/PID and rejects the malformed UPDATE0 pattern at terminal status; and (6) per-record `fsync` overhead and the 30/120/900-second progress windows are measured or bounded. Keep the frozen UPDATE0 artifact and its numerical result unchanged. The missing LoRA-B runtime hook markers from CKPTBACK0 remain a separate limitation; actual layer/recompute and update completion events must drive progress.
