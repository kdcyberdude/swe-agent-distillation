# Current attention CUDA graph operation packet

Default-off, operation first. No native model/training entry is modified. The
complete current profile shows a scheduling opportunity, not a guaranteed gain:
attention's152280 GPU events occupy0.654s device union within2.487s CPU scopes;
current gQ is only0.045s device time. Profile gaps include dependencies and observer
costs. Closing1.126s/update remains an E2E target, not an operation-level claim.

The candidate calls the byte-identical current centered-BF16/fused-pack core.
BF16 operands, FP32 accumulation/softmax, original addition order, analytic query0
rule, original explicit zero accumulators, Triton pack kernel and original
empty-fill lifecycle are unchanged. Source-only whole-core and inherited-admission
inverse checks pass. No .item or device synchronization appears in the captured
math. Python guards and counter mutations are capture-time side effects.

Preparation has an explicit phase/shape/stride/dtype/device/window key. It copies
real operands to static buffers, performs two warmups on the same side stream,
then captures one original invocation in an independent private pool. cuBLAS uses
the original pre-CUDA :4096:8 workspace setting; all strict matmul flags remain
unchanged. Autocast is off for this operation screen. The capture runs the original
analytic-row guard. Preparation restores all four counter dictionaries, including
fill incoming records, even on failure. Replay applies exactly one captured delta
per completed logical call; captured counter mutations never double count.

Each replay validates its metadata and strict flags, requires the same caller
stream, copies every input, launches the graph and clones every output into
independent storage. Private graph outputs never escape. Same-stream ordering
prevents the next static copy from overwriting an in-flight replay; independent
clones preserve earlier live forward/backward outputs. Changing real layer0→layer1
inputs, keeping previous outputs alive, and graph teardown are tested explicitly.
No event/synchronize/item call is inserted into the productive invocation.

The operation screen uses the existing actual same-forward local1627/window1024
fixture and reads/hashes it once after separate root admission. Safetensors
retains represented values but canonicalizes layout: the worker restores the
original metadata-recorded Q/K/V/gO strides into dense nonoverlapping CUDA
buffers before BOTH arms. This preserves the real head/time permutation and
its reshape/copy cost. It compares Y,
gQ,gK,gV against current eager execution on the identical represented inputs and
reports finite/exact/error diagnostics. Native-vs-captured repeats are retained
separately. Exact differences would hold scheduling qualification and require
workspace/kernel investigation; they do not independently prove a mathematical
error. No fresh FP32 oracle or model run is performed.

Seven alternating native/graph timing pairs per phase include input copies,
graph replay, output clones, Python validation and logical accounting. Report host
completion and CUDA-event stream elapsed time separately; the latter includes
stream gaps and is not summed kernel busy time. Capture/warmup cost is separate.
Both real layers validate static-copy/output correctness; one represented shape
is timed to avoid redundant screens. All absolute numerical, training quality,
global-shape, multishape memory and E2E gain claims remain held.

Resource proposal: one root-leased GPU4 or5 (GPU5 preferred for producing-card
fixture repeat), GPU6 excluded, one CPU/thread, RAM4GiB, allocator4GiB,180s hard
queue/worker limit. Exactly two graphs (forward/VJP) are allowed. New graphs,
implicit capture/eviction, cross-stream replay or changed precision contexts fail
closed. Per-graph static/output bytes and allocated/reserved memory are reported.
No shared pools are used. A full training cache could need many more keys; its
fit and preparation amortization are deliberately unqualified.

If the graph cannot capture the unchanged torch.mm/out_dtype or warmed Triton
operation, retain its phase-local exception. Do not silently fall back, widen the
job or promote a partial run. A specific unsupported capture node would motivate
a focused fusion or explicit workspace change with a new numerical contract;
there is no source-level blocker established now.

Root reviews preparation-v1.json's complete source map and independently issues
source_review, cost and current_authority under the existing retained-operation
schemas. Cost.contract equals PREP.operation_contract. Authority binds this worker,
cost, job label, physical GPU/UUID, boot, excluded_GPU6, exclusive_pair_screen,
current_owner_and_lease_check_passed and checked_monotonic_ns within60s.
Provide pinned preparation, source_review, cost, current_authority,
capture_metadata and capture_metadata_closure refs plus root_authorized=true to:

    assemble-v1.py --assemble --inputs /absolute/root-issued-inputs.json

It creates root-plan-gpuN-v1.json and root-manifest-gpuN-v1.json; it issues no
lease, authority or queue operation. diagnostic_timing=True and CUBLAS environment
are explicit. Runtime sets private NUMEXPR1 and creates the canonical output
before the single retained payload read. Root alone dispatches and validates full
source ancestry. CPU preparation uses named source/compact metadata only and never
imports Torch, reads tensors or changes live shared sources.
