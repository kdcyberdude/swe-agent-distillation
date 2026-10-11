# Native group operation preparation

This packet remains default off. No admission file, queue entry, GPU lease or
CUDA execution was created. It tests only original layers 56–59 with represented
BF16 hidden states and incoming gradients of shape `(1, 32768, 5376)`.
Successful execution would establish this group's native forward/backward and
allocator lifetime, not a full-model training fit or numerical/quality result.

The worker retains original factory25, original v1 materialization, 61 native
FSDP states, all 60 resident canonical raw shards, original nested MLP
checkpointing, and the group's actual 14 trainable parameter gradients. The
root operation enters a registered genuine FSDP root forward method; it does
not manually edit FSDP runtime state. Raw traffic must be eight group gathers.

The controller provides a 180-second bound, six-rank completion checks and a
48 GiB aggregate rank RSS stop proposal. Individual workers have 150-second
alarms, 120-second distributed timeouts, parent-death teardown, original queue
lease witnesses, and 22 GiB allocator caps. Controller RSS polling covers ranks
after their boot receipts; startup framework/native library allocations,
torchrun overhead, polling lag and shared mmap accounting mean this is not a
hard host-memory bound. Root must assess startup resources before admission.

The inherited materializer does not unpack removed dense projections. The
checkpoint header proves a BF16 tied embedding of shape `(262144, 5376)`:
2,818,572,288 bytes per GPU, copied separately to all six GPUs. Its CPU view is
mmap-backed; BF16-to-BF16 conversion requires no distinct full embedding
allocation. Six rank RSS accounting may charge shared embedding pages six
times. Canonical raw shard setup copies 2,745,630,720 bytes per rank and
16,473,784,320 bytes in total; it views full packed source tensors through mmap
but copies only shard intersections. Each rank can map the 23,265,352,448-byte
checkpoint. Mapping size is not resident RAM. Actual peak RSS, LoRA staging,
page residency, framework memory and distributed staging remain unmeasured.

Source proof checks syntax, default-off exits, rejection of PREP as admission
and the reversible root-hook fixture seam without importing a framework or
reading model payload. Its resource use is CPU44 and 147,495 source bytes.
PREP pins the direct candidate sources and BF16 factory chain. It is not a
complete transitive installed-source closure; root source review must add the
remaining imported adapter/framework identities before admitting a run.

The queue PREP is an inert proposal. A root review must assess these holds,
create a separately pinned explicit admission, replace the queue source map
with the worker's `queue_sources(admitted_plan)` result including admission and
review bytes, and assign isolated physical GPUs0–5 before enqueueing. Physical
GPU6 is excluded. No expandable allocator claim is used.
