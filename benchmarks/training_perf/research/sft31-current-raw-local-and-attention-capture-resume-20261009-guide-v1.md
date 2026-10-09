# Original-update1 diagnostic pair

This bounded run answers two missing-evidence questions after the resident raw
owner failed the original terminal pilot. It observes full local LoRA-B gradients
immediately before FSDP's unchanged `foreach_reduce` in both arms, and captures
native attention represented BF16 inputs, outputs and incoming/input gradients
in the qualified control. Existing arrays are post-reduction and existing traces
contain geometry only; neither can answer these questions.

Both arms preserve the original separate warmup, adapter/Adam reset, batch0
mask and normal first Adam update. The local observer keeps the original BF16
gradient reduction, argument identities and call order. Attention capture uses
rank1, layers1 and5, T1924, with recorded strides/scalars. The source proof checks
whole inverses and runtime namespaces; independent review exercises cleanup
and preservation of the first error. Actual cleanup writes per-rank receipts
and verifies restoration identities. Numerical, quality and speed qualification
remain held. Copies, finite checks, serialization and hashing disturb timing.

Root alone admits and queues the pinned packet. GPUs0–5 are exclusive; GPU6 is
excluded. Limits: CPU24/math4, RAM208GiB, original allocator envelopes,
worker150s/child180s/controller330s/queue360s, artifacts3GiB. Worst-case cost is
0.6GPU-hours. Actual closure must precede a separately admitted CPU payload
readout and native-versus-GPU accumulation numerical operation. Local drift
locates a boundary; it does not establish an erroneous operator. Missing
fixtures and failures stay unknown, with no automatic training retry.
