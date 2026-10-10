# Placement plus exact-input gate/up replay: held successor

Prepare Arm A after placement-only maximum-shape fit and original-six source/runtime closure. Keep ReadyV4 forward P2P; add CAC V4 cache to remove repeated frozen gate/up forward during outer checkpoint replay. Input VJPs, down, adapters, attention, FSDP gradient synchronization and global objectives stay intact. No new scheduler or implementation. Integration fit, numerical cohort, quality, comparable gain and dispatch remain HELD.

Use [placement factory][P] (SHA0be472b9…), [CAC binding V2][C] (09074064…) and CAC worker V4 (f038e64d…). Pin exact providers/predecessors, placement PREP/review, CAC PREP/runtime/finite receipts and Ready prerequisites. Reuse intact-example and unaffected cache arithmetic/lifetime proofs.

1. Construct ReadyV4 once with PlacementRuntime, then install CAC cache/grouped witnesses. Both complete factories construct ReadyV4; sequential calls discard one change. Privately replace binding's `route = current.build_route(plan, output)` with a supplied base factory executing original Ready build code with Runtime/ENTRY/AP/PREP/admission. Keep current bound to Ready utilities. Preserve MLP→V4 P2→GPU manual→Scope, installer/ready globals and private grouped-helper loader. Avoid recursion or outer-wrapper replacement.

2. Apply CAC training_source first, then four placement selection/two row-witness seams. Disjoint anchors: cache marker before forward layer phase, terminal after existing post-backward CUDA synchronize; placement after schedule.varying, initial/later selection, assignment and row witness. Reverse additions to exact Ready tensor c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e. Seed7, warm/reset, Adam1..6, checkpoint policy, global hashes/order and world/global_target_tokens normalization remain byte-identical.

3. Fix CAC LayerProtocol.phase's old original_corpus.per_rank[r].input_tokens check. Join marker SHA and actual ids.numel() to exact placement witness/policy for batch/rank: original example, input/supervised-suffix hashes, policy pin and T. Preserve original_corpus/global hashes/totals. PlacementRuntime.complete checks every warm/productive row. Standalone validators reject each other's keys: compose a narrow protected comparison earning two placement fields/three cache fields plus inherited changes; every unrelated corpus/math/objective/budget/state field stays exact.

4. Inject placement, marker/terminal and sustained callbacks jointly into both actual outer/main compiler dictionaries at the sustained update anchor. Use installation.__wrapped__.__globals__ for MLP installation and selected GPU original-context private loader for grouped helpers. Bind queued_leases/run to final globals with actual __file__, ENTRY/AP/PREP/admission. Install guards before physical CLI. Prove helper→published review→worker admission→manifest with the same complete PREP registry; never append unearned AP keys.

Cache keys already suffice: cycle=(owner generation, nonce, Adam step, batch SHA, local T); chunk=(layer, ordinal, rows); output adds immutable module/path/stem/spec. Rank is process/owner isolated; policy fixes the example. Forward stores one X BF16 clone shared gate/up and detached outputs. Every paired projection and EVERY hit checks actual torch.equal. Hits return independent clones through fresh OwnerFixedBase ctx/spec/generation. Original decode/matmul input VJP and raw version guards remain; down stays native. Grouped zero-native-call completion needs exactly two same backward-chunk hits/equality witnesses; stale/partial pairs fail.

Retire backward layers after inherited FSDP Work/device/all used-stream joins and VJPs return. BW0 terminal joins precede releasing inputs/outputs and reset/next Adam. Failed joins poison and retain cache/raw/prepared storage. Preserve native prepared current-layer eviction, two raw slots, cap/version/epoch guards and full context/method restoration.

Arm A per-rank warmup+Adam1..6: raw827/async413/sync414; joins1661 (=2×827+7 terminal drains); private VJPs4900; cache misses1680/hits1680/equalities3360; cached grouped pairs840; avoided logical frozen slices1680; native grouped FW GEMMs840/sibling hits840. All policy lengths stay1024<T<=1952, retaining two chunks/layer. Reader joins counts, row/cohort witnesses, terminal-zero cache and canonical rank-varying state hashes. Counts do not prove time savings.

Memory uses geometry and retained [CAC runtime metadata][R], without state payloads. Cache(T)=60×T×2×(5376+2×21504)=5,806,080T bytes:60 X clones+120 outputs. Raw peak3,346,366,464B remains:local2,745,630,720B+two slots600,735,744B. Cache+raw is a storage floor excluding activations, prepared weights, workspace, gradients, temporary BF16 weights and fragmentation.

|Rank/card|New max T|Cache GiB|Cache+raw GiB|Old CAC reserved GiB|Cap after1GiB reserve|
|---|---:|---:|---:|---:|---:|
|0/5090|1952|10.555|13.672|18.256|29GiB|
|1/5090|1934|10.458|13.574|20.684|29GiB|
|2/4090|1784|9.647|12.763|18.752|21GiB|
|3/4090|1581|8.549|11.666|20.422|21GiB|
|4/4090|1482|8.014|11.130|18.387|21GiB|
|5/5090|1933|10.452|13.569|20.535|29GiB|

Do not combine independent memory maxima to predict fit. Cache ledger rises0.908GiB on rank0, falls0.341/1.914/1.644GiB on ranks2/3/4. A hidden BF16[1,T,5376] plane is10,752T bytes; checkpoint/attention/MLP graph lifetimes remain, with no reconstructible peak here. Replay creates output clones up to42MiB/projection chunk. Repack concatenations/transposes coexist transiently; input VJP still creates then deletes a21504×5376 BF16 weight (~220.5MiB). New allocated/reserved/whole-card observations are required; maximum fit is unknown.

Next: close placement-only. Freeze combined inverse/import closure; prove physical main admission, real nested leases, ready/full context/restoration, wrong marker/rank/policy and failed-terminal retention. Reuse unaffected proofs. Root supplies reviewed AP/MF and placement+cache reader. Run one exclusive unprofiled original-six candidate, warm/reset/Adam1..6, CPU24/math4,300s/180GiB, original GPU caps; no trace. Close source/runtime/count/retirement and one finite terminal/local Adam pass; predeclare reduction-cohort tolerances. Compare cache increment against fresh placement-only, and placement against fresh original-assignment Ready, with identical productive boundary/same-interval energy. Broader quality/600s require eligible short evidence. Never multiply gains or claim25% proved.

Optional Arm B: separate backward-P2P V7 ablation after A closes. Earn reverse binding, first-BW root/layer drain, four stream fences and two-slot lifetime. raw827/async826/sync1 and, if both drains remain,1668 joins (=2×827+7 first-BW+7 terminal) need composed-source derivation. Exclude B from first fit screen.

Pins: CAC runtime6a389c293c578aef19fe77ebfe7f5ab89f2ee40b340aec2aac73695db4316458; closed observation6ef17a2eb811da0f3dc01292e48e5f7040a9ad3bb70f9ef8d62ec3fd54ad0935; policyc7313797267eca517798b518ad26474f53320757a3d7c935484d152a5fb01b31. CPU43/math1/empty CUDA,512MiB/60s; source/retained metadata<8MiB. No framework, actual job, token/tensor, raw trace or archive reads. Implementation, fit and promotion remain HELD.

[P]: /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-hardware-aware-placement-current-resume-20261011-worker-v1.py
[C]: /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-gate-up-base-cache-resume-20261010-binding-v2.py
[R]: /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-gate-up-base-cache-resume-20261010-actual-runtime-closure-v2.json
