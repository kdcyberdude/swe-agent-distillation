# Large SFT readiness after restart

The next integration is blocked by the checkpoint filesystem identity, not by a requirement to repeat old training or numerical prerequisites. Current boot is `16a0d926-5510-458c-b152-0d03b3cbc079`. The inherited checkpoint stat binds device `66308` (`259:4`); the current file binds device `66307` (`259:3`). Inode `64768465`, size `23265352448`, and modification time `1780676363000000000` agree.

The first controller runtime comparison is [condition_checkpoint](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31_row_only_cached6_isolated_perf_controller_resume_20261009_v1.py:33), before warm payload reading and child launch. It raises `Immutable checkpoint stat before warm conditioning`. The later [RawTrainingScope.audit_raw](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-raw-resident-training-resume-20261009-helper-v1.py:128) retains the same strict stat equality through the layer-sharded/P2 bindings. No GPU failure was launched to discover this.

`checkpoint_identity` is protected both against preparation and earned workload. `EARNED_FIELD_CHANGES` currently excludes it. A fresh AP alone does not resolve the mismatch. The minimum supported change is a new reviewed successor PREP/worker that binds `checkpoint_identity.stat` to current device identity and explicitly verifies the allowed transition, while retaining path, inode, size, mtime, header/content evidence and every strict equality guard. Preserve all historical files.

A pinned historical full-hash receipt records SHA256 `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20` for this exact path/inode/size/mtime. That scan took 11.3367 seconds on its old boot. The current path is on ext4 UUID `ecc3beed-3f35-48e5-808a-497fdcc803df`; persistent `/etc/fstab` dated 2025-11-02 names this UUID for `/`. This corroborates device enumeration change, but it is not a fresh full-payload checksum or an explicit old-plan volume UUID binding. Root must declare the cost before any fresh 23.265 GB hash. This audit read no tensor payload.

TP, CB, P2 and GF source admissions call pristine historical namespaces and stop at the GPU-accum F admission. They have no current-boot comparison. Thus old numerical/source/runtime receipts remain historical evidence within their original contracts. Live [ancestor_lock_witness](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b_sft_critical_path_profile_lease_resume_20261008.py:38) requires a fresh current-boot launch and live inherited leases. The old FULL240 CPU-layout fullhash guard requires same-boot evidence, but the raw candidate integration bypasses that retain/cache path. Do not rewrite old boots or rerun historical readouts to manufacture current witnesses.

At the queue snapshot, daemon 5308 was unpaused with no pending/running/orphaned jobs; GPUs0–5 had display owners only and were free. GPU6 was excluded and had an unrelated compute owner. NVIDIA 615.71.09 reported direct peer reads/writes OK, native peer atomics unsupported, PCIe max Gen4×16 for GPU0–5, and idle negotiated Gen1. These are driver reports; no transfer calibration or CUDA context was created.

Root sequence:

1. Bind current checkpoint identity in a new successor and complete its narrow source/render proof, with frozen tensor math and corpus unchanged.
2. Independently review and run actual fresh admission/source closure; create exact new AP/MF and expanded argv. The CB full registry is 40.7 MB, above this audit’s 16 MiB read cap, so full admission was not replayed here.
3. Recheck current UUIDs, memory/lease/queue state, then run the bounded exclusive GPU0–5 original six-batch genuine Adam 1..6 integration. No CPU tensor offload or peer atomics.
4. Require actual six-update source/runtime/fit/finite closure before sustained 600 s. Keep all numerical, pilot, broader-quality, controlled-performance and equivalent-quality holds explicit.

The companion JSON retains exact source pins, current proof presence, the queue snapshot, hardware identity, old boot receipt identity, contract field names, and limitations. Only these two audit files were created; no frozen files, queue state, GPU contexts or model bytes were modified.
