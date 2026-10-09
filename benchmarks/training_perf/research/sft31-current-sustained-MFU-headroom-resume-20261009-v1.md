The current qualified large-SFT loop is **5.1547% useful MFU** against its existing nominal dense BF16 reference. For the **same useful work and six-GPU allocation**, exceeding 50% requires the six updates to take **less than 12.862837s**, or **2.143806s/update on average**, versus 124.768078s today. That requires **9.6999× useful throughput**, an 89.6906% elapsed reduction. These are algebraic targets; the evidence does not establish attainability or a physics ceiling.

| Scope | Useful work | Time | Useful MFU |
|---|---:|---:|---:|
| Current six-update loop |7.229557560377344e15 FLOPs|124.768078s|5.1547%|
| Same work at50% equality |same|12.862837s|50%|
| Current complete child |same numerator|206.068951s|3.1210% derived|

The loop includes interupdate checks and waiting, excludes setup/warmup/export, and uses genuine changing batches with 58910 inputtokens and 2365 supervised targets. The81.300873s child-minus-loop residual is not one removable phase. The current performance result carries scoped earned pilot reuse, **no fresh numerical/broader quality qualification and no two-hour sustained result**. The fresh paired control is a separate 1.9562% observation; the historical 2.5578% reference is not compounded into this target.

The numerator sums useful linear/head/LoRA/PLE forward and required gradients plus the exact causal/window attention estimate over measured rows and all ranks. It excludes checkpoint replay and omits softmax/norm/activation/reduction/optimizer scalar arithmetic. One FMA counts two FLOPs; this is a model-work estimate, not executed instructions. The denominator sums the pinned worker's 209.5TF/s 5090-name constant or 165.2TF/s fallback constant per selected device, totaling 1124.1TF/s. **Actual clocks, attainable kernel throughput and mixed QAT W4-forward/BF16-VJP capacity remain unknown.**

The source-bound passive update6 profile supports this priority:

| Observed category across six ranks | Time scope | Decision |
|---|---:|---|
| Native packed/scales preparation |4.98–5.92s direct GPU union;5.12–6.14s pageable HtoD kernel sums|Avoid repeated preparation/transfer within explicit memory and lifetime caps.|
| Collectives |11.11–19.27s NCCL union;8.38–8.53s source-bound prefetch union|Join actual payload/ownership/arrival descriptors; preserve existing genuine prefetch.|
| Compute |6.28–10.59s non-NCCL union;Marlin3.31–5.53s and attention1.51–2.40s kernel sums|Reduce unnecessary full-group/replay work and tune actual shapes/architectures.|
| CPU layouts/optimizer |Layouts33–40ms;clip54–57ms;Adam4.7–6.4ms|Lower priority for this captured workload.|

**These intervals overlap and must not be added or treated as removable time.** GPU busy includes copies and NCCL. Cross-rank GPU clock calibration and the true critical rank are unqualified; a single profile cannot prove a hardware bound. The first-batch warmup's covered executed matrix work is 2.9451× its useful estimate, exposing redundant-work opportunity, but incomplete coverage and mixed precision prevent using that ratio as a physical MFU ceiling.

The fixed schedule uses one sequence/card/update, 1225–1952 local tokens, with about9.2–10.4k global inputtokens. This plausibly amortizes 31B weight movement poorly; it does not prove 50% impossible. Repartitioning/packing existing work needs unchanged mask/position/loss/update semantics and appropriate qualification. Increasing effective batch or changing allocated GPUs creates a **separate cohort**; smaller denominator alone is not an improvement against the current six-card result.

The next cheap decision is the **root-owned large-SFT pipeline candidate's actual scalar companion join**: select one real packed/scales group, establish shape/dtype/bytes/ownership/lifetime and memory/memlock limits, then admit one bounded allocation-inclusive native operation comparison. Preserve exact I32 packed weights, BF16 scale bytes, arithmetic and strict gates. Existing compact summaries already justify this prerequisite; another full trace merely to repair metadata aggregation is unnecessary. No new experiment is dispatched by this audit and no gain is predicted.

A sustained claim needs productive SFT continuation with continuous optimizer state for at least two hours and useful MFU >50% in every declared five-minute window, using actual represented useful work and the capacity of all six allocated cards, including waiting. 50% equality requires 4.04676e18 useful FLOPs over two hours. The illustrative same-mix count is 3358.51 updates; real sequence lengths require perupdate recomputation. Repeating the six benchmark fixtures does not establish training quality. Report whole-job time, selected-board energy and time/energy to equivalent quality separately. Loop board energy currently 153921.945J; derived total mean board power1233.664W, excluding CPU/RAM/PSU.

Evidence: [qualified cached6 readout](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-cached6-layout-reuse-readout-resume-20261009-result-v2.json), [six-rank followthrough](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-layout-retained-profile-readout-resume-20261009-followthrough-v1.json), [actual candidate metadata](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_cached6_layout_reuse_pair_resume_20261009_v1/worker/candidate/result.json), [machine-readable audit](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-sustained-MFU-headroom-resume-20261009-v1.json). All retained source and JSON hashes used by this audit are pinned in the JSON. No raw trace/tensor/framework/GPU call or running-source edit occurred.

Refreshed UTC:2026-10-09T13:52:51.421387+00:00
