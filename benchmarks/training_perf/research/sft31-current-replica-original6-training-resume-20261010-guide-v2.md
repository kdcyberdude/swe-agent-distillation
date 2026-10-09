V2 fixes the independently reproduced V1 source blocker: the grouped-binding receipt write could replace an original training error with its own write error. Frozen V1 remains rejected and unchanged. The new `_original_raw_route_context` captures and rethrows the identical primary, guards the original receipt write, attaches its secondary error as an exception note and emits a bounded stderr fallback. A receipt failure alone still fails the job. Normal grouped receipt data and the entire generated tensor-training source remain unchanged.

The held [preparation](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-preparation-v2.json) is candidate-only, observer-free and default-off. [Entry](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-entry-v2.py) and [controller](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-controller-v2.py) use the unchanged pinned installer-v1. No actual AP, MF, enqueue, GPU/framework/tensor work or root/stage edit was performed.

The [source proof](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-source-proof-v2.json) passed118 checks in4.315s,30.2MB VmHWM and1.428MB explicit source/metadata. It executes the actual context function against successful, primary-only, combined-primary/receipt, cleanup-only, broken-stderr and broken-add_note cases; compares successful V1/V2 receipts; proves complete V1 inverse, strict6 tensor-source equality, callable namespace identities, constructor cleanup and allsix count cases. The separate held preparation/in-memory AP/MF schema check passed63 checks. It did not admit an actual plan/manifest or bulk rehash the inherited300-source registry.

The original workload remains discarded warmup, common220 reset and six continuous AdamW updates on the original six batches. Native forward,410 raw owners,220 LoRA objects, BF16 linear VJP, masks/objective and global clipping are unchanged. Private replica32 backward remains a new body, rather than a proved global arithmetic-preserving change. Each rank must close120 warmup+720 productive strict regions,840 restores before CPU additions and420 complete/False5 backwards; allsix totals5040/2520. Actual update1 closure, independent28-boundary values/receipt and retained constructor proof are mandatory prerequisites. Native FP64 significant/zero-row failures and unknown tails remain held; exact boundary/state hashes are diagnostics.

Use600s/rank,630s/child,690s/controller,720s/queue and2GiB artifacts; exclusive GPUs0–5,24CPU/math4/rank,208GiB RAM, board caps0/1/5=30720MiB and2/3/4=22528MiB with1024MiB allocator reserve. The optional early-two-update stop is not implemented: known instrumented update1 loop11.909s/child44.542s already supplies the cheap cost screen, and hard deadlines bound the unchanged trajectory. No controlled speed claim follows from those measurements.

Future exact label: `sft31_current_replica32_original6_training_resume_20261010_v2`. AP: `sft31-current-replica-original6-training-resume-20261010-admitted-plan-v2.json`. Candidate terminal directory: `/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_replica32_original6_training_resume_20261010_v2/worker/candidate`. Canonical future closure/integrity names remain `sft31-current-replica-original6-training-resume-20261010-closed-readout-v1.json` and `sft31-current-replica-original6-training-resume-20261010-integrity-v1.json`.

Root must independently review exact V2 entry plus installer-v1 and create the actual review/AP. Protected admission is unchanged: only default_off,dispatch_allowed,source_sha256 and hold_reason may differ from preparation, with root_source_admission the sole added field. AP sources equal preparation sources plus exact preparation/root-review/corrected-onegate/candidate-init pins. MF sources equal actual AP sources plus exact actual AP path/hash only. Use the exact diagnostic/all-six resource schema and controller argv ending `--output {output}`; the queue already expands the worker directory. Call actual entry.admission(actualAP) and queue.validate(actualMF) with complete source verification and concrete output/argv before enqueue. The source-only fake schema check cannot substitute for that admission.

After actual original6 CPU closure, separately admit shared-native forward-only scoring of the new saved terminal and actual retained default6 terminal on holdout44, with .01nat point and one-sided upper95/bootstrap10000/seed7 predeclared. Later LoRA-A gradients, full Adam6/export/memory integrity require the genuine trajectory. Strict-native6 is absent, so a default-versus-strict causal quality ablation needs separate evidence. All numerical, pilot, controlled speed, broader quality, time-to-equivalent-quality and hardware-limit qualification remain false.

Source-only schema verification:

```sh
taskset -c 46 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 benchmarks/.venv/bin/python benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-source-proof-v2.py --verify-preparation
```

Frozen SHA256s:

| File | SHA256 |
|---|---|
| installer-v1.py | 8927c422458b3d4136a41c12ad2b2a6c3f76145507541ef6c78bb0707f9addde |
| entry-v2.py | 4f35289d7079fb6c0bd92e1a58e347d843f0c219524dbb1a0148fdcab6446e55 |
| controller-v2.py | ee1757f9841ae824ceff7e0df046910e56ddf6c01d956c9cb5cfe99bc0b25868 |
| preparation-v2.json | d6cba666931532e27109b5cfaf6aab81fbd9b13ba778ce074fd7350131a394c6 |
| source-proof-v2.py | c1c3df26c0fb0123d4879962290c044d92eb8f5ee0cd9ecc64f8137d00e86c48 |
| source-proof-v2.json | 64f0cec0d17e79b7b60f1f9bc72c900e4c599f4bc5e930b979146c2bea9d88e4 |
