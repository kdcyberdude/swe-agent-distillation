# Held two-buffer backward raw prefetch component

The private owner now permits the existing next-layer prefetch in both forward
and backward phases. Backward59 retains the final forward raw59 bytes and
prefetches raw58; each following recompute prefetches the next reverse layer.
There are exactly two existing allocations, with the original 3,346,366,464-byte
per-rank raw cap. The owner loader, raw geometry, native math, private VJP,
optimizer, tokens and objective retain their frozen source contracts.

FSDP's installed benchmark Torch2.13 `pre_backward` issues its default implicit
next all-gather before the recompute wrapper. The old wrapper skips its broad
join when current raw59 is reused. This successor explicitly calls the inherited
`drain_FSDP` at the first backward entry before issuing raw58. Every later layer
keeps the old Work/device joins and consumer retirement. Each raw asynchronous
gather retains its input/output/Work, waits on its issuing stream, records a ready
event, and fences all four audited shared FSDP communication streams. The caller
waits when the next slot is promoted, so the current raw buffer remains available
to every private VJP until its original consumer joins finish.

The source proof executes the actual private factory and installed FSDP dispatch
bodies with metadata collaborators, without importing a framework or reading
model payloads. Six descriptor ranks have identical host collective issue order:
237 gathers, 236 asynchronous gathers, 240 entries and 1,400 guarded private VJP
entries for the original warm plus Adam1 protocol. The two new first-backward
joins raise the broad join count to 476. New boundary Work/device and reverse
Work/ready-fence failures retain both slots, local shards and the private group.
The existing frozen forward-prefetch proof is reused for unchanged cleanup and
alias contracts. Descriptor stat values belong only to this CPU fixture.

`prepare-v1.json` is a held component, with no GPU job or admission. The binding
requires an explicit `backward_prefetch=True` switch in both the root binding
and actual plan, plus `phases=["forward", "backward"]`. Root must compose this
into a new private continuous worker, bind source prerequisites, update exact
asynchronous/join counts and run a bounded runtime ordering, fit, finite and
short performance screen before promotion. CUDA/NCCL ordering, numerical
correctness, fit, performance and training quality remain unqualified.

The older instrumented profile attributed about 0.533 seconds to backward raw
gather residence, with no measured overlap. It motivates this screen but does
not establish a material end-to-end gain or achievement of 25% useful MFU.
The measured result must account for the additional boundary joins.

Preparation uses CPU43, empty CUDA visibility, one math thread, 4GiB RAM and a
120-second wall limit; source/metadata reads remain below 32MiB. Frozen mount,
renderer and prior P2/GF providers are unchanged.
