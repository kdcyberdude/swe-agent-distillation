# Held current-route reverse raw prefetch packet

The minimal candidate enables the existing next-layer gather during backward
and adds one first-backward FSDP drain per warm/productive pass. It preserves all
existing broad device joins, represented-byte checks, cache retirement, two raw
allocations, and failure retention. It is **source-only, default off, and not a
launchable worker**. There is no performance, numerical, or training-quality
claim. No GPU, queue, lease, model, tensor, or trace payload was accessed.

Current binding is placement/replay sustained worker -> combined worker ->
combined candidate's private cache factory -> gate/up binding-v2 -> ReadyV4
build_route -> integration-worker-v1 build_binding -> continuous forward P2
owner and protocol. The ReadyV4 wrapper preserves that builder. Combined
candidate replaces the cache factory's Ready factory call and placement marker,
not the raw builder. The builder compiles the exact P2 owner after replacing
warm/Adam1 ledger limits with continuous limits and supplies it through
`make_scope_module.__globals__['load']`. The cache binding subclasses
`make_scope_module.__globals__['LayerProtocol']`. These two actual seams are
therefore the correct insertion points; substituting a standalone old backward
worker would bypass current placement/cache composition.

`candidate-v1.py` accepts only the exact pinned current builder definition. It
returns it unchanged by default. With `enabled=True`, it adds two owner source
edits and installs a subclass in the actual factory's protocol globals before
cache composition. The unchanged loader still returns the continuous owner.
The old backward-prefetch draft's mechanism is reused, without importing its
older worker/admission/count pipeline. Original continuous counts remain intact.

The source schedule for backward layer k is:

```text
FSDP pre_backward(k): unshard(k), implicit prefetch(k-1)
  -> join existing FSDP Work + device work
  -> retire previous raw slot after all marked consumers
  -> promote raw(k), wait ready(k), check represented local bytes
  -> issue raw(k-1) on prefetch stream in second slot
       -> retained Work.wait on issuing stream -> ready(k-1)
       -> fence four FSDP comm streams before their future operations
  -> replay(k), private frozen input VJPs(k), attention/shared-KV gradient work
  -> next-layer inherited Work/device joins
  -> retire current consumers and gate/up cache(k)
  -> consume prefetched raw(k-1)
```

At the first backward entry raw59 is already current, so inherited
`new_gather=False` skips its FSDP drain. Yet FSDP pre_backward has already issued
its implicit gather. The added drain closes that cross-communicator seam before
raw58 is issued. The terminal layer0 drain and cache expiry remain unchanged.
All ranks must retain identical FSDP/raw collective issue order, not merely
identical raw issue order. Future FSDP stream fences are inserted before the
current replay/body can issue later communication. No remote atomic queue is
introduced; advertised peer access with native atomics=0 is sufficient only for
the already-selected collective route, subject to runtime verification.

Input ready and storage retired are different dependencies. Raw(k-1) ready
allows next consumption; only all consumers of raw(k), including private VJP
streams, permit overwriting its slot. The existing raw descriptor/VJP guards
must continue to reject consumption of a noncurrent layer. Shared K/V output
activations and their complete gradient fan-in are unchanged; raw storage
retirement is not permission to drop those activations or producer gradients.
The cache's existing layer-exit check explicitly requires two returned broad
device joins and each marked consumer-stream join. It poisons cache state on
exceptions, including an exception from the new first-backward drain through
its outer enter wrapper. Owner poison retains slots, Work, shards and private
group after failed joins. Neither cleanup nor this cache lifetime proof changes.

**Why event-only join removal is held:** replacing device synchronization with
an event on the caller misses FSDP all-gather/copy-in/reduce-scatter/all-reduce
streams. Recording only those four events can still miss private consumer
streams or any later enqueued shared-consumer work. Waiting only for raw-ready
does not prove slot-retired. A later narrowing must identify a final enqueue
point for every consumer, gather their retirement events, preserve collective
host issue order, and supply that new evidence to gate/up cache expiry. Removing
the cache's `device_before + 2` requirement without that proof is unsafe. The
first screen deliberately preserves those joins; they may bound its gain.

One focused CPU45 check ran under a 120-second timeout and 1GiB address-space
cap, with one math thread and no framework imports. It executes the generated
builder with metadata collaborators, executes its new protocol and actual
rendered `prefetch_next` body, checks the unchanged continuous count expression
and actual owner-loader interception, and verifies an explicit dependency DAG.
It rejects changed source, unchecked bytes, consume-before-ready,
overwrite-before-retired, missing shared-consumer retirement, incomplete
gradient fan-in, and rank collective-order mismatch. The DAG perturbations
verify the written schedule contract; they are not CUDA/NCCL simulation or
proof of actual full-route installation. See `check-v1.json` for exact scope.

The next root-owned bounded screen is:

1. Compile the rendered builder into the private Ready factory namespace used
   by combined `_combined_base_factory`, preserving the one Ready provider,
   architecture-aware placement, cache/grouped reuse, centered/fused attention,
   head, loss normalization, checkpoint, optimizer and original corpus. Create
   distinct candidate worker/AP/MF/source pins and strict transition checks.
   Explicitly bind backward opt-in in actual plan and update actual-route readers;
   old forward-only runtime expectations must fail rather than silently accept.
2. First one warm/reset/genuine Adam1 original-batch run, exclusive GPUs0-5,
   GPU6 excluded, root lease/queue admission, hard wall limit 180s including
   setup. Verify 237 raw gathers, 236 async, 240 layer visits, 1400 private
   VJPs, unchanged raw cap 3,346,366,464 B/rank and unchanged cache caps.
   Relative to control there are two additional first-backward drains over
   warm+Adam1; include existing cache terminal drains when checking total joins.
   Verify forward_only=false, exact rank-equal issue ledger, byte checks,
   successful cleanup, native direct P2P evidence, and actual Adam state change.
   Abort on ordering, fit, guard, or cleanup failure; retain failure artifacts.
3. Only after that gate and a useful measured opportunity in the current
   profile, use the original six selected batches in matched control/candidate
   short runs from the same state, same observer scope, serial exclusive
   allocation. Proposed hard cap 180s/arm, 360s total. Warm+Adam6 yields827
   gathers,826 async,840 visits; one added first-backward drain per pass.
   Keep baseline finite/gradient evidence and compare same-placement inputs
   and gradients as scheduling regressions. Continue the independent absolute
   reference/quality work; changed hash alone is diagnostic, not disqualification.
   Stop a clearly slower candidate. Record wall intervals and board energy on
   the same useful-work denominator, with no fabricated bandwidth claim.

Risk class: arithmetic-preserving scheduling change with substantial distributed
ordering/lifetime risk; provisional until actual route, cleanup and numerical
regressions pass. Longer matched quality and 600 productive seconds are reserved
for a promising proposed milestone and root allocation. The existing baseline
is 19.796% MFU,5.41024s/update;25% requires4.28407s/update. There is no evidence
yet that overlap removes the required1.12617s/update. Existing asynchronous
forward overlap, broad joins and gate/up reuse cannot be counted as new gains.
