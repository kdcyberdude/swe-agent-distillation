# Shared dense startup verification: one sound amortization

CPU/source-only independent analysis. No payload reads, live query, implementation or qualification. [Exact JSON](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_shared_backing_repeated_hash_source_analysis_v1.json).

## Repeated work

The current mixed profile inherits `CurrentRuntime.configure`. Each of six candidate workers hashes **410 readonly dense tensors / 58,573,455,360 bytes** before policy factory construction: **351,440,732,160 logical hash-input bytes** across six ranks. `tensor_sha` makes transient 16MiB `.tobytes()` chunks. This is one shared dense object, not six private dense models. Original-factory fresh readers do not use it. [Configure](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/native_CURRENT_shared_MLP_stream_runtime_v1.py:151), [hash helper](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/BASE_shared_host_cycle_worker_v1.py:11).

These are source byte counts. Hash time, DRAM traffic and critical-path fraction are **unmeasured**; concurrent scans are not six serial elapsed durations.

## Existing guarantees

Before scanning, each rank retains original execution/source/lease/cgroup admission; earned BASE and component proof gates; exact READY/creator receipts; original plan/header/checkpoint stat/spec inventory; live MainPID/start/invocation/argv; exact dense and packed FD `(dev, ino, size)`; all four seals; readonly mappings; host-memory guard. [READY gate](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/BASE_shared_host_cycle_common_v1.py:135), [FD/provider checks](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/shared_frozen_native_provider_v1.py:243).

The owner starts packed preparation beside CPU dense creation, joins the packed child, releases writable consumers, seals, then publishes READY and launches workers. It retains backing until all readers exit. Creator source and destination hashes occur **before sealing**. Those hashes alone do not establish a labeled final post-seal byte proof. [Creator hash](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/shared_frozen_native_provider_v1.py:105), [publication](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/launch_native_CURRENT_shared_MLP_stream_cycle_parent_v1.py:257), [creator lifetime guard](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/shared_frozen_memfd_backing_v2.py:26).

## Smallest sound successor

Have the exact owner hash all410 **after sealing**, once, against original creator digests. Publish one create-only verification receipt before READY, binding the original plan, creator receipt, source closure, owner epoch and the exact dense FD/fstat/seal identity. READY links it. Each reader keeps every existing metadata/FD/seal/layout/owner/native/UUID guard and validates that receipt for the same immutable object; only its redundant full dense payload scan is removed. A plain boolean, path-only cache or old pre-seal hash marker is insufficient.

This substitutes one owner scan for six reader scans: **292,867,276,800 fewer logical hash-input bytes**. Including unchanged creator source+target scans, this part changes from `8D` to `3D` (62.5% fewer logical hash inputs). This is not a measured timing or bandwidth improvement.

All240 native packed hashes, ordered kernels, FSDP/LoRA, objective, READY checks before Step/cleanup, raw gradients/state/export/original fresh proof and capacity/timing gates remain. [Lifecycle checks](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/native_CURRENT_shared_MLP_stream_runtime_v1.py:248).

## Required review and discriminator

Moving byte verification from every reader to one owner changes the storage provenance trust boundary. It needs a focused independent source review of final sealing/publication, same-object receipt binding and refusal paths. Reuse unchanged numeric reviews. Tiny sealed-memfd fixtures should reject stale owner/inode/plan/hash inventories and premature publication; then one candidate-only matched cycle should retain every original correctness/state/cap gate and charge all new verification/setup. Capture hash/attach phase timestamps. No speed promise or current source change follows from this note.

Final sensor cost ledger still waits for ROOT's sealed observer and update closure hashes.
