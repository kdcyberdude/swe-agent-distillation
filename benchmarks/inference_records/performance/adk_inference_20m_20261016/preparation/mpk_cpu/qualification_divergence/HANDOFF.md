# CPU qualification and divergence handoff

At 2026-10-17 02:49 UTC, `audit.py` independently inventories 12 contiguous
closed Qwen shards: 1,150 exact native/candidate pairs and 1,152 active numerical
bindings. Each paired GPU receipt is hash-bound and exit 0. Existing full grading
and represented-input numerical audits are reused, not executed again. Shards
12–31 and the final unchanged whole-corpus grader remain required. The queue at
02:48 had shard12 running; E2B native-state v2 GPU/CPU jobs were pending.

31B native B1 is qualified on all 1,501 examples: 1,280/1,319 GSM,
160/164 HumanEval, 18/18 retrieval. Its actual 600-second actor window records
7,019.54 prefill tokens/s, 48.265 decode tokens/s, useful-matrix reference MFU
7.4605–7.7021%, and six-board energy 865,541.75 J. Existing denominator and
partial-work limitations remain binding. The two-request history screen has
54 measured responses plus three warmups; its two changed sequences and other
logprob failures reject the apparent wall-time improvement. No B2 gain is qualified.

E2B state v1 was superseded **before launch**, with zero model startups, because
the V1-only observer did not support the installed API V2 runner. It was not an
inference failure. V2's frozen five-file bundle, original public inputs and
closed-control provenance hashes independently close. It has eight controller,
ten read-only-state cases, exact-image AST/no-native-method-override evidence,
and the original 1,174-file private compiler cache. GPU evidence remains pending.

The strongest next causal diagnostic is already queued: reproduce the exact
original nine native responses (original B6 then first three B1 calls), then
capture actual GPU1 registered tensor hashes, selected settings, runner class,
source hashes, and bounded logical-token buffers. Only after its independent
CPU closure should the original failed six-request compiled API observation be
prepared and admitted. Neither executor switching nor eager execution fixed
the retained API losses, so repeat variants or a new full corpus are unjustified.

`inference_adk_e2b_state_control.py` preserves the baseline policy apart from
port and official read-only extension. Its `contract()` binds closed native
evidence, exact failed API requests/responses, same observer bytes, original
image/settings and private compiler bytes. The actual-complete-contract
preparation script intentionally depends on the future native closed audit;
CPU-ready protocol tests alone do not establish that contract now.

One concrete integration gap remains: `inference_adk_e2b_state_audit.py` calls
`preparation/audit_e2b_API_state_control_v1.py`, which did not exist at inspection.
The prepared auditor does exist at `/tmp/audit_e2b_API_state_control_v1.py` and
already implements independent reproduction/provenance, raw cache/preemption,
actual UUID/rank and state comparisons. Before API admission, copy it into
preparation and pin the dependency. No live job currently lacks that dependency:
the API job remains unadmitted. Preserve its partial-failure retention and do not
add an automatic GPU successor. `compare_state.py`
provides the reusable **diagnostic** state comparison, with five passing
standard-library tests; it deliberately does not substitute for that closure.

The comparator distinguishes absent tensors, representation/bit differences,
source differences, settings differences, V1/V2 runtime, and missing logical
matches. Even equal registered tensors exclude unregistered dynamic per-layer
embeddings, KV allocations, workspace, full past input history and reduction
order. State mismatch can guide the next intervention; equality does not prove
causal equivalence. A future first-divergent-step trace must capture actual
token positions, slot mapping, attention metadata, layer inputs and logits under
the same public prompt/history, without reference answers in model inputs.

No new GPU request is needed: reuse the already-admitted bounded native9 job
and prepared-but-unadmitted API6 continuation after its mandatory predecessor.
No complete persistent decoder exists in the audited evidence for any of the
three models. Selected Mirage projections/softcap operations inside vLLM do not
establish persistent subgraphs, complete model decoding, or a persistent vLLM
execution adapter. Offline E2B MPK development can proceed independently.

Owned outputs: `audit.py`, `handoff.json`, `compare_state.py`,
`test_compare_state.py`, and this handoff. No source outside the assigned
directory was changed; no CUDA import, model startup, Docker command, GPU query,
reservation, inference, or profiler was run by this agent.
