# Default-off current-layer decoded BF16 cache preparation

The owner-private cache and private source-composition seam are ready for review. The stdlib scalar/source proof passes; no GPU worker, admission packet, job, numerical qualification or performance result was created. Dispatch remains held until root's complete-update profile establishes a useful decoder cost.

The current route is sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py, SHA256 7410379a6e7e1c50f295a4620c8b53ec2f283596cc101cdd66b0dd3cf20537aa. Its underlying sharded GPU-activation V4, MLP arithmetic, native forward preparation, FSDP protocol, objectives and board limits remain frozen.

## Concrete contract

candidate-v1.py defaults enabled=False. Enabling it substitutes only OwnerFixedBase.backward's decode expression. The existing owner.raw executes on every VJP before lookup, including hits. The original generation/reduction checks, BF16/shape/device/contiguous validation, reshape, matmul and return remain byte-invertible to the frozen source. Individual autograd contexts never retain W.

The key is generation + explicit layer + path + stem + both frozen raw fingerprints (shape, stride, storage offset, dtype, device, pointer, version). Entries also retain and compare the exact q/scales objects. Actual sharded V1 raw returns its retained values tuple; it does not construct fresh views on duplicates. A replacement object sharing an address cannot hit. Cached W's complete fingerprint is rechecked on each hit.

The maximum is one current layer, capped before allocation at 1,067,974,656 bytes (1,018.5 MiB). Invalid returned decodes remain privately pending until cleanup joins; a failed decoder publishes no cache entry. Native prepared caches remain separate.

installer-v1.py composes private copies of five exact pinned owner/binding sources. It adds only owner-cache construction, decode lookup, joined eviction, and device-join receipts. A returned FSDP/device join is recorded after LayerProtocol.drain_FSDP or the existing cleanup device synchronize. A new join attempt first revokes an old receipt. Eviction runs after the owner's existing used-stream synchronizations and before native/raw release. Failed device or used-stream joins retain decoded/raw ownership and the frozen V2 primary/cleanup/receipt error handling. No synchronization, group, gather, phase, dtype, algorithm or CPU staging is added; begin_phase does not clear W.

All 1,400 warm/productive private VJPs, 237 per-rank gathers and 240 outer layer entries remain required. A hit is a full original VJP and matmul. The installer uses copied namespaces, preserves exact source inverses and invokes the unchanged protocol's descriptor restoration.

## Evidence and costs

The final proof-v1.json reports 0.0376 seconds, 155,987 exact source/scalar metadata bytes and 23,536 KiB RSS, with CPU45, empty CVD, math threads1 and a 512 MiB address-space cap. It checks genuine duplicate hits and unchanged scalar matmul results; raw/checkpoint/stream/W mutation guards; generation/stem/address separation; preallocation cap rejection; joined layer eviction; cleanup failure retention and stale receipt revocation; failed decode handling; actual layer/VJP descriptor restoration; actual V2 primary and both secondaries; default-off behavior; and unchanged frozen source files. It imports no framework and reads no tensor, trace, checkpoint or archive payload. This is a source/lifecycle proof, not tensor numerical evidence.

The earlier sealed feasibility note supplies geometry only: 700 decodes per backward, 410 distinct stems and 290 duplicated decodes, with potentially avoided BF16 output materialization of 49,985,617,920 bytes per rank/backward. Those counts and bytes are not measured gains or DRAM/PCIe/P2P traffic. The cache leaves every ordinary matmul weight read and the gather schedule intact.

The previous V4 reserved-memory maximum plus the full cache is a conservative planning sum of 10,150,739,968 bytes, not a new measured peak. Future execution must retain board caps of 30,720 MiB on physical0/1/5 and 22,528 MiB on physical2/3/4, plus the existing 1,024 MiB allocator reserve. Actual allocated/reserved peaks and cache counters must fit those unchanged limits. GPU6 and other recipes remain excluded.

## Admission holds

1. Root must inspect the pending measured complete-update decoder cost before deciding whether to integrate.
2. A future separately pinned worker/controller/AP/MF and independent source review must compose this seam into the current MLP route; no such worker exists here.
3. The cheapest permitted next screen must use actual represented q/scales and incoming gradients, prove exact decoded W and unchanged contraction results, and exercise repeated stems and a maximum global layer. Existing references may be reused only after their represented-input, gradient and math-contract joins pass.
4. A genuinely matched warm/reset/batch0/Adam1 diagnostic must retain counts, finite state, appropriate gradient checks and measured memory caps. Old absolute-accuracy and training-quality holds remain held.
5. Promotion requires >=25% average useful MFU over >=600 continuous productive seconds, with measured DRAM, PCIe and P2P bandwidth and board power over that same interval. Include all training waits, communication, optimizer and interupdate checks. Source geometry and first-update timing do not establish this milestone.

Only the assigned new namespace was written. No running implementation, global SFT/adapters, GPU queue, dashboard/status or GPU resource was changed.
