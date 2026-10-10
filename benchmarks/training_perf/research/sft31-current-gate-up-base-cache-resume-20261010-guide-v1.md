The gate/up cache V1 is held source preparation. It has no worker, AP, MF, queue
entry, or dispatch authorization. Its ancestor mount V2 route failed before
training because the helper-loader composition did not expose `storage_guard`.
A successor must bind the repaired scope route and receive independent review.

The candidate reuses the retained base-output-cache prototype and its 31 checks.
It retains one detached original BF16 X per layer/chunk, shared by gate/up. Each
original paired projection and each replay call checks actual values with
`torch.equal` before consulting the output cache. Matching keys alone never
permit a hit. It leaves down projection uncached.

The OwnerFixedBase change is the prototype's exact forward-return source inverse.
Every call still creates a fresh context and spec; its entire original input-VJP
backward remains unchanged. Replay returns an independent detached output clone.
The original 1024-token chunk split, MLP arithmetic, concatenation, outer checkpoint,
loss, global token weighting, LoRA, gradient accumulation and optimizer code stay
outside the two owned training-source marker seams.

The binding joins actual repetition, corpus SHA and local input count before
the original forward-phase callback. Cache retirement for completed backward
layers follows successful inherited FSDP/device/used-stream joins. After the
original `loss.backward()` and device synchronize, the terminal callback requires
last backward layer 0, drains FSDP Work/device work, then joins every used stream
before releasing all retained inputs and outputs. Any failed comparison, clone,
join or unfinished cycle poisons the owner and retains committed cache objects.
The additional terminal joins and equality synchronization costs are unmeasured.

For all 60 layers at maximum 1952 local tokens, original X uses 1,259,274,240 bytes
and the two outputs use 10,074,193,920 bytes: 11,333,468,160 retained bytes per rank.
Clone, transient and allocator reserve are additional. The current CB planning
reserve does not establish fit. The prototype's native-forward timing covers
other projections and replay; removable gate/up critical time is unknown.
No 25% improvement or numerical/training-quality/MFU promotion is claimed.

The source proof uses the actual private route factories and rendered outer,
main, tensor, MLP and OwnerFixedBase sources. It verifies exact source inverses,
callback binding, default-off rejection and absence of framework imports.
It reuses the 31-check receipt and closed common-input/VJP fixture review without
reading the fixture payload or rerunning scalar stand-ins. Actual replay values,
autograd, CUDA cleanup, fit and timing still need a separately admitted screen.

Run the bounded source proof with CPU 44, empty CVD, math threads 1, 4 GiB/120 s and
source/metadata 32 MiB. The candidate and binding default entrypoints print their
held state. Root owns every later resource admission and GPU decision.
