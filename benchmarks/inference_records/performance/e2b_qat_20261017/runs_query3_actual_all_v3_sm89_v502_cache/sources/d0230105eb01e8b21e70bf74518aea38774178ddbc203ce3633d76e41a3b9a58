# Next q3 diagnostic: identical inputs from actual decode

The original375-response model witness failed on both architectures even though
the earlier standalone represented-input operation checks passed. Preserve that
verdict. Investigate actual model attention operands before attributing a cause
or proposing any replacement qualification. No new numerical tolerance or task
quality margin is authorized by this diagnostic.

Use a separately queued native MTP2/QAT/BF16/standard-verifier V2/uni/async/eager
engine with the same prompt, assistant, 32K ceiling, max sequences128, P8192,
memory.65 and APC. One original128-token warm request populates the unchanged
prompt cache, followed by120greedy17-token diagnostic requests. Ignore-EOS is
restricted to that short diagnostic. This captures operation inputs, not a new
attempt to pass the failed token comparison.

On the first selected global512/8Q/1KV q3 call with120contexts, retain actual
represented BF16 Q, physical paged K/V, block table, query offsets, valid KV
lengths and all native scale/causal/window/softcap metadata. Run original native
and exact qualified q3 helpers on those same live operands with distinct output
buffers. Preserve candidate output and all existing MTP hooks/counters. Record
both full outputs and their own eager/graph-word checks before model execution
can change the operands. Capture only one call per card. This extra diagnostic
work must never be credited as serving FLOPs or timed as an MFU improvement.

Audit fixed context indices0,39,79,119 against a fresh CPU FP64 reference, using
all valid KV positions, each context's actual causal query positions, and every
head/output coordinate. Require positive query counts no larger than3; record
any incompatible metadata as a failed capture instead of silently substituting
a different case. Unused physical pages/slots are excluded by the captured
block table and lengths. They are not valid input data or a finiteness gate.

Keep the original prospective budgets: both outputs must have normalized RMS
error<=0.0078125 versus FP64 and maximum excess over the nearest-BF16 rounding
floor<=0.0625times reference RMS; candidate/native normalized RMS<=0.015625.
Require all live output coordinates finite, exact source/shape/dtype/lease
identity, and own graph/eager words. Preserve full error distributions and
outliers, failures and original raw bytes. An independent CPU closure must
rederive the saved reference and metrics.

Budget each GPU0/SM120orGPU2/SM89 diagnostic at the existing4CPU/24GiBqueue/
22GiBDocker,24GiB GPU cap and380s child+20s scoped cleanup/420s whole; GPU6 is
excluded. Generated tensors/caches stay onAlex. Prepare CPU routing/forwarding
and actual constructor/argv checks before admission. Independent CPU work is
limited to1CPU/8GiB/300s. Queue order and actual owners remain authoritative.

Passing would qualify only the sampled actual-input arithmetic. It would not
erase the token mismatch, prove its cause, qualify full model/graph/serving
behavior or establish benchmark nonregression. Any later proposal must state
its remaining model, performance and user-approved quality requirements before
execution; preserve the original1501items and reference scores.
