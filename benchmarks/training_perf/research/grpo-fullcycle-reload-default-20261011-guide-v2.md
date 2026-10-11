# Single active LoRA slot reload

Bridge v1 remains frozen. Bridge v2 removes the free-second-slot assumption.
Installed `LoRAModelManager.lora_slots` and `adapter_slots` read `max_loras`;
`capacity` reads `max_cpu_loras`. These are different limits. The original E2B
actor runtime explicitly checks `max_loras==1`; large actor runtime metadata
must be checked at integration rather than inferred from its CLI defaults.
V2 reads the actual manager fields and active ID list and requires precisely
one active slot, only the prior epoch registered, and no hidden eviction target.

At the locked complete-K6 boundary, it retains the actual prior LoRAModel and
all of its CUDA A/B tensors locally. It constructs independently cloned fresh
A/B with original alpha64/rank32 scaling. After the source/lease/snapshot guard,
it removes the prior slot, registers and activates the fresh ID, synchronizes
actual copies, checks the guard again, and only then publishes the new epoch.
There is no CPU copy and no second-slot requirement. Future old-epoch requests
are forbidden. Actual graph mapping and epoch invalidation remain part of the
authoritative actor guard, not implied by slot metadata alone.

The guard's exact witness binds adapter snapshot version, source/lease identity,
drained graph epoch, donor writes disabled and zero asynchronous optimizer
writers. It runs before prior retirement and before publication. Any exception
after removal may leave a partial slot; v2 retains prior and new objects in a
failure registry, invokes fail-closed and leaves admission disabled until actor
teardown. It never advertises rollback or resume on failure.

Transport v1 remains frozen. Transport v2 adds an explicit source version and
exclusive writer guard before staging and before retirement ACK. A strong
reference prevents free; it does not prevent an asynchronous optimizer or
another writer from changing the source values. Root must hold the actual
exclusive writer barrier through peer-copy completion and imported-view
retirement ACK. Failures retain storage until owner teardown. Actor receipt
checks the same transported source version. These source-only contracts do not
qualify the actual cross-process implementation.

Seven strict CPU mock cases pass: default-off, busy epoch, snapshot mismatch,
successful single-slot order, partial registration, partial activation and
copy-synchronization failure. On each mutation failure, prior CUDA object
retention and fail-closed behavior are checked. No framework or GPU was used;
actual actor slot binding, TP2 and full-cycle runtime remain unqualified.
