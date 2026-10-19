# QAT inference observers

These modules retain useful-work observations for the original Gemma4 E2B QAT
checkpoint. Artifact storage recovered after an external host restart; full
checkpoint hashes match the original. Native validation remains in progress.
They do not establish50% MFU or preserved task accuracy.

- `inference_adk_qat_scheduler.py` observes native asynchronous query positions
  and sampled heads; it continues to reject speculative decoding.
- `inference_adk_qat_spec_scheduler.py` is a separate opt-in GPU-ngram observer.
  It counts post-stop emitted tokens and committed positions, excluding rejected
  drafts, unused tails, stale/cancelled work and padding. Native source and
  original checkpoint-config hashes guard its narrow contract.
- `inference_adk_qat_spec_witness.py` reconciles four bounded native calls against
  independently returned cache-hit and output-token counts. V96 exposed native
  randomized internal request IDs.
  The corrected witness pins that native mapping, rejects ambiguous IDs and
  preserves independent responses before reconciliation. V110 passed all four
  native calls: 148 emitted tokens and 12,192 uncached prompt tokens reconcile
  independently. This establishes accounting, not throughput or accuracy.
- `inference_adk_qat_mmap_scheduler.py` changes only storage for the original
  observer. Preallocated MAP_SHARED JSONL avoids per-step file-extension writes;
  valid zero-work padding remains compatible with the existing reader.

The retained CPU checks include stop/length tails, two optimistic in-flight
steps, stale/cancelled work, ID reuse, independent response reconciliation,
legacy-reader compatibility and completed-write recovery after SIGKILL:
[29 speculative checks](../inference_records/performance/e2b_qat_20261017/preparation/spec_ledger_v96_CPU.txt)
and [six storage checks](../inference_records/performance/e2b_qat_20261017/preparation/mmap_ledger_v100_CPU.txt).
The corrected client/internal ID reconciliation passes
[11 targeted checks](../inference_records/performance/e2b_qat_20261017/preparation/spec_witness_v110_CPU.txt).
These are CPU fixtures, not native performance or quality qualification.

Run those three regression files with `uv run --no-project --with pytest
--python benchmarks/.venv/bin/python python -B -m pytest -q -p no:cacheprovider`,
setting `PYTHONPATH=benchmarks/training_perf` and `CUDA_VISIBLE_DEVICES=`.
Keep run outputs/caches on the artifact disk after it has recovered.

The human authorized deleting generated artifacts while keeping QAT weights.
Downloaded weights/data, retained benchmark evidence and inputs/snapshots
required by pending tests stay protected. The committed cleanup plan selects
24 private workspace/cache directories from 12 completed zero-task-error runs,
after verifying retained inference evidence. Cleanup completed through the
local CPU queue; net available space increased426.57GiB and V101 has started.
The original256MiB cleanup worker's cgroup OOM and the successful8GiB
continuation are retained. The
[failure diagnostics](../inference_records/performance/e2b_qat_20261017/preparation/storage_failure_v103/README.md)
are preserved on the healthy repository disk.
