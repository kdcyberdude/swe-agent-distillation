# Useful GPU utilization during coding evaluation

Higher MFU did not produce faster task completion in the larger-batch follow-up. E4B reached **42.56% useful matrix MFU**, compared with **31.61%** in the earlier fast sample, but took **17.63 minutes instead of 12.03 minutes**. Its uncached prefill work increased **2.19×**, while the cached fraction of prompt tokens fell from **67.14% to 32.12%**. Agent trajectories also vary between runs; this is an observed comparison, not a controlled attribution of the entire slowdown to caching.

The practical objective is faster completion of useful evaluation work. MFU, cache reuse, task outcomes and elapsed time must be considered together. **50% useful MFU has not been achieved.**

## Completed larger-batch validation

The follow-up used 128 E2B / 64 E4B actors, 128 maximum vLLM sequences, 16,384 scheduler tokens and four workspace setup slots. Every canonical task was attempted once per model, and all 258 attempts completed. Atomic actor-return receipts verified maximum simultaneous actor counts of 128 and 64. Grading could continue without holding an actor admission slot.

- E2B: 521.42 seconds through grading; inference finished after 422.03 seconds, leaving 99.39 seconds of grading. Useful matrix MFU was 16.07% through grading and 19.85% through inference. Generated output averaged 1,933 tokens/s over the complete cohort. Sampled mean board power was 299.26 W. Raw outcome: 3 resolved / 129 attempts, 102 graded, 27 context/no-patch outcomes.
- E4B: 1,057.98 seconds through grading; inference finished after 1,055.50 seconds. Useful matrix MFU was 42.56% through grading and 42.66% through inference. Generated output averaged 831 tokens/s over the complete cohort. Sampled mean board power was 411.21 W. Raw outcome: 10 resolved / 129 attempts, 125 graded, four context/no-patch outcomes.
- Combined model intervals: 1,579.40 seconds, or 26.32 minutes, excluding model startup. The earlier 128/48, seq128, 8K-token sample took 19.16 minutes. The larger profile was not selected for speed.

E4B's sampled KV-cache usage reached 98.38%, compared with the substantial headroom in the earlier 48-actor profile. No scheduler preemptions were observed. These observations support retaining a smaller scheduler budget and testing the GPU handoff with the earlier 128/48 profile; they do not isolate the independent effects of actor count and scheduler token budget.

Read-only hardware samples were collected during actual inference, without adding synthetic requests. In the separate 60-second E2B sample, Tensor Active averaged 32.03%, SMs Active 79.44%, DRAM reads 649.01 GB/s and writes 76.49 GB/s. E4B's separate sample recorded 57.93% Tensor Active, 92.24% SMs Active, 420.63 GB/s reads and 95.02 GB/s writes. Counter coverage exceeded 99.94%. **Tensor Active is a different metric from MFU**, and these are loaded 60-second windows rather than ten-minute qualifications or matched workload windows.

## Implemented queue and GPU handoff

The official actor's return boundary is now recorded independently of grading. A waiting coding agent can take the released admission slot while the original process finishes the unchanged official verifier.

Once every actor for a model has returned, the runner requests vLLM shutdown and keeps the container alive for CPU grading. It checks that the selected UUID has no remaining CUDA compute owners before admitting the next model. The next model can load while previous grading continues. Finished task children hide CUDA from their verifier subprocesses; serving and active actors retain their original visibility.

Under the default 24-CPU / 128-GiB campaign limit, active serving and actors get 20 CPUs / 96 GiB. Earlier-model grading gets four disjoint CPUs / 32 GiB while the next model runs. The last model retains its CPU/RAM cap until grading ends. The exclusive GPU lease ends after all model servers have drained, while any remaining CPU grades continue. Native shutdown logs, actor timing, resource updates, GPU release and campaign completion receipts are retained.

Model grading intervals can overlap. Campaign `wall_seconds` includes cold startup, model loading, tools, inference, grading and cleanup; summing overlapping per-model durations is not a campaign wall-clock measurement. Per-model GPU telemetry stops at release, and its mean power describes the sampled serving window.

CPU verification passed 56 checks against the pinned organizer environment. A subsequent 10 targeted checks passed after adding CPU-only verifier visibility. They cover real evaluator wiring, actor admission during a blocked grade, drain opt-in, continued container lifetime and preservation of the official server's unlinked shutdown log. The complete GPU handoff validation used the previously faster 128/48, seq128, 8K-token settings.

## Completed GPU handoff validation and current defaults

Both full 129-task cohorts completed. Cold campaign wall time was **1,598.40 seconds / 26.64 minutes**. The GPU campaign occupied **1,352.34 seconds / 22.54 minutes**, including both cold model loads. The card was released **246.06 seconds / 4.10 minutes before campaign completion**. E4B's remaining grading tail was 245.40 seconds; final cleanup accounts for the small difference. In this sample, E2B's grading tail was short, so E4B loading overlapped it by only **1.51 seconds**. A large improvement in two-model completion time is not attributed to that overlap.

- E2B: 426.74 seconds through grading; 421.46 seconds through inference. Useful MFU was **19.31% / 19.55%** over those respective intervals. Sampled serving-window GPU busy averaged **96.53%**, power **343.65 W**. Raw outcome: **6/129 resolved, 102 graded**, 26 context/no-patch outcomes and one other ungraded attempt.
- E4B: 866.01 seconds through grading; 620.61 seconds through inference. Useful MFU was **26.79% / 37.38%**. Sampled serving-window GPU busy averaged **99.25%**, power **421.60 W**. Raw outcome: **7/129 resolved, 120 graded**, nine context/no-patch outcomes.

The per-model task intervals sum to 21.55 minutes versus 25.21 in the original frozen sample, a 14.53% observed reduction. Cold wall time includes model loading and differs from that sum. This is one stochastic comparison, not a confirmed quality-preserving speedup. The older 128/48 sample remains the fastest observed task-time sample at 19.16 minutes; its cold controller took 24.46 minutes.

Combined useful MFU was **23.25% over GPU campaign time**, including cold loading, and **19.67% over full cold evaluation time**. Per-model inference MFU, per-model full-evaluation MFU and these campaign values use different explicitly recorded denominators. GPU busy is a serving-window diagnostic; excluding a CPU-only tail changes that window and is not proof of faster kernels.

Independent checks found all 129 actor markers per model, maximum simultaneous actor counts 128/48, no model calls after actor return, no calls after GPU release, and no remaining CUDA owners at either release. The next model started after the first CUDA release. CPU grading continued successfully, using the recorded resource caps. All 258 complete attempts and their timing receipts are retained.

The user-directed **throughput defaults are now 128 E2B / 48 E4B actors, seq128 and 8K scheduler tokens**, with actor/grade overlap and GPU handoff enabled. The original 32/12, seq64 batching control is preserved in `benchmarks/official_adk/single_gpu_reference_tuning.json`; `--no-overlap-grading` preserves the old admission behavior. This adopts the requested throughput operating mode, **not an accuracy-qualified winner from the original bounded pass**. The fresh E4B raw resolved count (7 versus 8) and graded count (120 versus 127) fail that pass's original gates. No quality-preservation claim is made; the scorer's 55 failed positive controls also remain unresolved.

Handoff evidence: [complete results](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/pipeline-handoff/result.json), [resource and phase validation](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/pipeline-handoff/state.json), and [retained timing hashes](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/pipeline-handoff/timing_retention.json).

The original four-profile pass plus both bounded implementation follow-ups used **165.11 conservative active minutes**, counting follow-up cold startup and CPU grading, within the three-active-hour ceiling. No GPU work remains. Including the frozen reference, 1,677 model-task attempts are retained: 1,676 completed and the original one censored attempt, covering 129 unique canonical tasks. No model/API fees, new dependencies, PR or push were involved.

## Fixed evaluation contract and limits

Both follow-ups use original Gemma-4 E2B/E4B QAT W4A16 checkpoints, BF16 activations/KV and no fine-tuning or adapters. The declarative Mini-SWE ADK agent, sampling, official compactor, 32,768 combined input/reasoning/output/summary context, 180-minute agent cap, 100 tool calls and 500 model turns remain fixed. An optimization-run deadline can censor an attempt before its per-task limit; partial records remain preserved.

The local test environment remains unsuitable for clean accuracy claims: 55 of 129 supplied-reference positive controls fail, with dependency and network issues among the diagnosed causes. Raw resolved counts are retained for comparison, not presented as certified competition accuracy. Reference fixes and verifier internals stay inaccessible to acting model UIDs.

MFU counts cache-aware, dense-equivalent useful matrix operations against the same fixed 209.5-TFLOP/s dense BF16/FP32-accumulate denominator. NVIDIA lists that dense rate separately from sparse and lower-precision rates in [the RTX Blackwell architecture whitepaper, Appendix A](https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47). It excludes cached queries, padding, scalar/dequantization overhead and scheduler recomputation. More uncached prefill can increase the numerator while making task completion slower. Inference MFU includes setup and tool waits until every actor returns; it is not isolated kernel utilization. Original frozen-reference MFU bounds and all four earlier profiles remain documented in [the capped-pass report](agentic-coding-5090-report.md).

All 258 completed follow-up episodes were checked for provider activity after the official actor-return marker: none was found. This includes the model calls used for ADK summaries.

Completed follow-up evidence: [results](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/pipeline-followup/result.json), [phase and retention state](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/pipeline-followup/state.json), and [timing retention hashes](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/pipeline-followup/timing_retention.json). Runtime state remains on `/alex/gemma_swe_artifacts/ce-optimize/agentic-coding-5090/`.
