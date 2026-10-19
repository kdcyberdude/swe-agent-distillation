# Independent closed E2B audit, v9

Stdlib only. The auditor never imports Torch/Mirage, starts a model, queries a
GPU, launches a profiler, container or job. It refuses to read worker artifacts
until the specified queue receipt has a finished_utc terminal field. Closed
failed/timed-out runs are audited as partial failures, never silently discarded.

The expected stage4 graph is source-pinned by SHA20983f50...:20,167tasks,
845events. Types120=18,944;122=521;123=50;124=280;125=355;127=15;BEGIN10=1;
TERMINATE0=1. Actual full-model graph tensor names are canonicalized, but alias
relationships, shapes/strides/offsets, task order, task parameters, event edges
and first-task entries must equal the sealed complete graph. The small numerical
chain is checked against its own generated graph and cannot pass as this graph.

Closed audit command (ONLY after the primary notifies terminal completion):

    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= taskset -c 31 \
      benchmarks/.venv/bin/python -B \
      benchmarks/training_perf/mpk_staging/e2b/closed_audit_v9/audit.py \
      --input-dir /alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_mpk_screen_v4/generation \
      --spec /alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_mpk_screen_candidate_v4/screen_spec.json \
      --spec-sha256 7795096343d496e3108973ee57d8aa52a061afeb15f91c0cdb56a01b0b85503d \
      --queue-receipt /home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-mpk-fullgraph-screen-native030-20261017-v4/receipt.json \
      --output NEW_OWNED_PREPARATION_JSON

The audit independently checks:
- Fresh native case85 against retained natural335-token output, nine actual
  native control records, and natural stop reason. It does not claim all nine
  reproduce exactly or erase the prior native case79 divergence.
- All16 numerical operations, exact required norm/GELU/RoPE native-bit gates,
  finite outputs and frozen FP64 .01/.1 gates. Linear bit differences remain
  separately reported. Numerical failures prevent short-model milestone success.
- Separate numerical and full35-layer generated graphs/traces.
- Raw uint64 profiler binary SHA, little-endian header, exact worker/scheduler
  global block namespace, allocation geometry, contiguous write prefixes, unused
  capacity tail, BEGIN/END/event-counter pairing and all graph task counts.
- The first completed launch's host interval must be positive and <2^32ns to
  bound the raw32-bit globaltimer ambiguity. A longer host/export bound stays
  unverified even if individual modulo durations look plausible.
- Every CSV row equals a decoded raw event. The pinned tg4 Perfetto protobuf
  packet/track-event/interned-name fields are parsed with a narrow stdlib wire
  parser; all paired names/event numbers/raw timestamps must match the same
  raw events. No synthetic trace is used as runtime evidence.
- Natural335-token candidate completion, unchanged stopping, no retained failure
  and the declared eight-step early slowdown screen. No speedup is inferred.

CSV event_no is a per-worker counter, not a global task ID. Thus source-graph
edge equality plus full executed type counts do not prove each individual
owner→reader edge's GPU timing. First-step trace coverage does not prove all334
later model steps were resident/traced. The trace stores raw32-bit timestamps;
a single wrap can make Perfetto visualization ordering misleading even when
raw/CSV pairing and a bounded circular span are valid.

The only positive milestone is native prefill + resident persistent35-layer
model steps + HOST sampling/token loop with short correctness and trace evidence.
It is not a complete persistent autoregressive device loop, full serving pipeline,
full functional quality qualification, or matched600s performance result.

CPU verification already completed: actual sealed expected graph counts/event
ranges; five synthetic parser/lifecycle safeguards. Synthetic fixtures live only
in temporary test directories and are explicitly not retained as GPU evidence.
No current/pending worker logs have been read during preparation.
