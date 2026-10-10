Default-off large SFT GPU-accumulator update1 screen

Run one original warmup, restore the common 220 LoRA parameters and recreate Adam, then execute the original batch0 forward/backward, FSDP reductions, global clipping and Adam1 on all six cards. No new boundary observer, quality forwards, model change, direct GPU final cast or early timing hook is added. The exact operation-tested candidate is `f0e5311a225675c592e5d456afb7d960566bbffcd98968fb18270541b671d0b9`.

The candidate keeps replica32 and the original reverse head/chunk/replica FP32 addition order. Its accumulators stay on GPU, then complete accumulators move to CPU once before the original CPU BF16 casts and return. Both actual SM89 and SM120 canonical operation closures are protected preparation pins and mandatory entry-admission gates. Their exact pairs/repeats remain diagnostics; old absolute reference failures remain held.

Owned files share the `sft31-current-GPU-accum-full-update1-resume-20261010-` prefix. `entry-inverse-v1.json` recovers the corrected observer-free original6 entry; `controller-inverse-v1.json` recovers its complete rendered controller; `installer-inverse-v1.json` recovers the earned update1 installer. The entire tensor-training source matches the old source after reversing the single startup `torch.set_num_threads(4)` to `2` change. The endpoint, counters, deadlines and CPU allocation changes are explicit independent seams.

Root admission remains required. The AP copies every protected preparation field; only the existing admission fields may change. Its source registry is the protected preparation registry plus the exact preparation, root review, one-gate and init-memory pins. The actual MF adds only its actual AP pin. Never add a separate manifest-only independent-review pin. The expanded MF output must equal the immutable job `worker` directory; the queue expands `{output}` itself.

The root review must retain `corrected_one_gate_revision >= 3`, exact `one_gate_prerequisite` and `init_memory_prerequisite`, `replica32_cost_screen_passed: true`, `source_review_passed: true`, and reviewed hashes for the new entry and installer. Root must freshly hash every source, call the real `entry.admission(actual_AP)`, validate the actual manifest and expanded command, then obtain exclusive GPUs0–5 leases. GPU6 is excluded. Source proof does not confer CUDA eligibility.

Proposed controller command (root creates AP and MF):

```text
/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-GPU-accum-full-update1-resume-20261010-controller-v1.py --run --plan /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-GPU-accum-full-update1-resume-20261010-admitted-plan-v1.json --output {output}
```

Resources: exclusive GPUs0–5; CPU12 and two math threads per rank; host RAM180GiB; unchanged per-card board increments and allocator reserve; rank240s, child270s, controller285s and queue300s. Retained artifacts are capped at1GiB while running and after child closure. CPU12/math2 differs from the earned CPU24/math4 reference; timing is a separate diagnostic cohort and cannot supply a controlled throughput ratio.

Expected evidence is the actual outer/child/rank receipts and leases, common initial220, original warmup reset/batch0 with417 targets, per-rank post-FSDP reduced-gradient digest and global norm, trajectory,220 parameters and880 Adam entries at step1, full220 adapter export, original raw410/grouped lifecycle, allocator peaks and cleanup. Each rank must show120 warmup and120 productive nested regions,120 complete backward returns,240 pre-accumulation flag restorations, restored registry and unchanged native class. The dedicated receipts are `GPU-accum-update1-backward-rank<N>.json`, `GPU-accum-update1-grouped-binding-rank<N>.json` and `GPU-accum-update1-ready-rank<N>.json`.

Compare scalar/digest metadata with the pinned earned R32 update1 closure and paired reader first. Exact corresponding saved bytes can reuse finite analysis after a source/geometry/byte proof. Any difference requires a separately admitted bounded finite/state pass. Post-FSDP gradient differences do not identify a first unreduced local error; differences alone do not establish numerical failure. No additional q59 fixture is needed for this screen.

The source proof uses a framework import blocker, whole-source inverses, actual architecture gate reads, a compiled outer/nested-initializer scalar execution, real installer registration rollback and outer primary-versus-cleanup cases. It never executes the real framework main, payloads, AP admission, queue or CUDA. A completed update1 screen is runtime integration evidence only; numerical, new pilot, controlled complete-training performance, sustained use, time to equivalent quality and hardware-limit claims remain held.
