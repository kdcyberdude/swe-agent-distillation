# CMU task/event design: current large-SFT application

Updated 10 October 2026, 19:40 IST. The goal remains at least25% weighted
useful MFU over600 continuous productive seconds on GPUs0–5. The latest
completed sustained observation remains11.4748% over607.346s; the following
short candidates do not replace it or establish a comparable gain.

The [lecture study](large-SFT-megakernel-CMU-lecture-20261010-v1.md) covers
all29 pages and ten inspected diagrams. Its useful mechanism is to release
work at its true dependency boundary. A consumer needs completed input
bytes and mathematical reductions; a buffer becomes reusable only after
every consumer finishes. Those are different events. The lecture's serving
results do not establish performance for this training backward/optimizer
or for our mixed4090/5090 PCIe topology.

For attention, each softmax row needs every valid key's maximum and sum;
backward delta needs every valid P×dP contribution. A task scheduler cannot
skip that fan-in. We preserve native FP32 reductions, causal/window masks,
ordered GQA additions, BF16 tensor-core products with FP32 outputs and
original genuine optimizer updates. We first fused surrounding packing and
dS pointwise work, where removing intermediate traffic can help without
changing the expensive products. This adds no FP64 training contractions.

For communication, the current layer consumes one packed raw GPU buffer
while a second receives the next layer. A slot is identified by owner
generation, phase, visit, layer and slot epoch. Completion events protect
promotion; consumer joins protect overwrite/release. Existing FSDP joins
remain intact in the first implementation, and backward remains synchronous.
The retained profile now measures real overlap: 59 forward raw gathers
have 0.556412 s of NCCL residence, with 0.518008 s overlapping current-layer
compute. The 59 backward gathers have 0.533187 s of residence with no
compute overlap. These instrumented rank2 observations identify a
backward scheduling opportunity; they do not predict a distributed gain.

| Actual experiment | Evidence and remaining limits |
|---|---|
| Forward two-buffer P2P original Adam1 | Six-GPU exit0,237 gathers/240 visits,118 async gathers,237 own-shard byte checks, matching issue ledgers, clean release and bounded raw storage. Independent source/runtime closure passes. Producer observer6.607745s/15.8231%MFU; all-rank UTC union6.608025s/15.8225%. Detailed finite scanner returned, but report serialization failed; hashes/statistics were lost, exported tensor evidence remains held. |
| Generic fused attention components | Four local/global jobs on both GPU types pass all16 declared represented-input numerical screens, exact repeats,182 high/residual parity values, compiler/count/fit and fill-restoration gates. These qualify the retained operations only. |
| Generic fused attention original Adam1 | Six-GPU exit0 with64320 original warm+productive matrix calls,6720 forward/6720 backward pack calls,3360 fused launches and360 restored fill regions per rank. Producer observer6.108685s/17.1158%MFU; all-rank UTC union6.109885s/17.1125%. Independent source/archive/runtime and one351.104MB model/optimizer pass close: finite tensors,1320 Adam1 scalars, nonnegative moments and ordered six-shard terminal reconstruction. |
| Combined direct P2P and fused packing original Adam1 | Six-GPU exit0 at16:48:37IST. Producer observer5.935451s/17.6154%MFU; all-rank UTC union5.936112s/17.6134%. Both original controller/count/order/buffer/fill contracts pass. Independent source/archive/runtime and one351.104MB finite-state scan pass in8.000s on CPU, with all1320 Adam1 scalars and ordered shard reconstruction. Model and all six optimizer-state hashes match the earlier fused-packing metadata. This remains a short provisional observation, with no matched gain or600s qualification. |

Both short learner candidates report exactly matching six-rank gradient
hashes/norms against the earlier centered Adam1, with matching initial
adapters and batches. This is a retained metadata preservation diagnostic,
not an absolute numerical reference or broader training-quality proof.
See the [diagnostic](large-SFT-CMU-Adam1-gradient-metadata-diagnostic-20261010-v1.json).

All30 directed training pairs advertise peer access, while native peer
atomics are not advertised. The actual P2P learner log records ten directed
P2P/CUMEM channel edges; the other twenty are unobserved. Missing entries
do not prove CPU staging or a physical transport route. A remote atomic
task queue therefore needs capabilities and visibility guarantees that
cannot be assumed here. Use local queues and explicit completion edges.

Useful MFU credits the model's original forward/backward work. Residual
products, checkpoint replay, packing, scheduling and synchronization cost
time without increasing that numerator. Improving GPU busy percentage
alone can therefore leave useful MFU low. A larger fused kernel also
needs enough resident producers, registers and shared memory to make
progress; fusing everything can reduce tensor-core efficiency or deadlock
a waiting consumer pool.

The [fused learner readout](sft31-current-attention-fused-pack-training-resume-20261010-learner-runtime-readout-v1.md)
retains every qualification hold. Matching historical terminal and optimizer
hashes are diagnostics, with no reread of the older tensor payload.

The bounded six-GPU rank2 profile completed with exit0 at16:29:50IST to
measure the real two-buffer issue/ready/promotion/retirement edges. Its
independent source/archive/runtime and passive observer closure pass. The
first 903.069 MB retained trace analysis exceeded its CPU44/4GiB/300s budget
and exited142 without an exported report. A separately admitted corrected
parser indexed interval unions once and added bounded progress/failure
export. One new retained-trace pass completed in 24.599 seconds, including
raw EOF, digest and source attribution; no training rerun was needed.
The [retained failure](sft31-current-P2P-two-buffer-prefetch-resume-20261010-profile-trace-timeout-decision-v1.md)
separates the successful profile capture from failed CPU analysis. A
source-only audit identifies repeated sorting of the same GPU interval
lists as a concrete parser scalability cost, not a training bottleneck.
The [independent profile interpretation](large-SFT-CMU-P2P-profile-interpretation-20261010-v1.md)
separates generic FSDP prefetch labels from actual raw-buffer issue labels.
The combined learner's
[source/runtime and finite-state evidence](sft31-current-P2P-fused-pack-combined-resume-20261010-learner-runtime-readout-v1.md)
now closes. Its new multi-update owners pass CPU lifetime/count/cleanup
checks, but the first six-original-batch integration failed before model
execution: a late source wrapper dispatched back into itself. No optimizer
updates completed, so no MFU result exists. The frozen V2 namespace repair
now passes actual nested main/outer rendering after all factory mutations
in both integration and sustained modes, with the training tensor source
and fused core unchanged.
An actual Adam6 source/runtime/finite closure remains required before 600 seconds.

After restart, the checkpoint device field changed66308→66307. A fresh,
bounded full23.265GB hash pass verifies exact retained payload and header
identity. The new source successor retains strict controller/raw-owner
equality checks. Independent review caught its first preparation confusing
the ledger's descriptive scope with the distinct protected training scope;
that failed source control is retained. The corrected preparation rebases
only each identity's device field. This is source readiness work, with no
new training result or rerun of old numerical references.

The strict mount V2 source admission passed, but its actual original-six
launch failed before model construction at18:55:43IST. The continuous
context bypassed the inherited P2P helper-loader wrapper, so the original
raw scope lacked `storage_guard`. All six ranks hit that local constructor
contract; no optimizer updates or MFU result exist. The retained
[failure receipt](sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-storage-guard-failure-v1.json)
keeps failed launch energy separate from productive training. Restore the
wrapper and verify the concrete nested initializer and cleanup paths before
dispatching its successor; do not run the optimizer-state reader for this
failed launch.

The next scope V3 run reached model/NCCL setup, then failed at19:14:34IST
before warmup or productive updates. It retained the P2P wrapper but
bypassed the outer MLP replay wrapper, leaving its readiness context unset.
The [readiness failure](sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-readiness-failure-v1.json)
has zero completed learner updates and no MFU. The minimum V4 preserves
the entire original MLP→P2P→attention→Scope chain, with an integrated
initializer/readiness regression. These are implementation failures; they
provide no evidence of a hardware limit.

The full-context V4 original-six run completes at19:36:58IST with exit0.
Its current/archive source check passes for601 sources and all twelve
executed-source witnesses. The subsequent CPU runtime reader stops before
finite tensors because the root review omitted inherited lease/state
validator providers. Preserve the successful source closure and failed
readout separately; continue from the retained closure without another
training run or archive scan. Runtime and finite Adam6 qualification remain
held until the continuation validates them.

Both exact-current-size packed-uint8 all-gather controls pass on GPUs0–5.
Auto and forced Simple median max-rank completion times are about 9.19 ms
and 10.24 ms for the two payload sizes; their differences are under 0.05%.
The modeled ring payload rate is about 24.4 GB/s, not a physical wire-byte
measurement. Keep the learner protocol unchanged; this screen supports
investigating overlap and remaining compute rather than a protocol switch.

Measure improvements under
controlled allocations. Use that evidence to
choose finer event dependencies, selective replay/cache removal or larger
tensor-core tasks. Repeat the600s milestone after a meaningful implementation
gain. Same-interval DRAM and PCIe rates remain unknown; existing board energy
uses distinct per-board observer endpoints. No hardware ceiling is proved.
