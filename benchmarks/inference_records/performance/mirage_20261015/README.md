# Six-GPU Gemma and Qwen inference investigation, 15 October 2026

Current Qwen request: **xhigh reasoning**, changed from medium by the user.
New runs require xhigh prompts and an amended qualification contract; FP8,
MTPk4, thinking preservation, BF16 KV and32K combined context stay fixed.
Historical medium evidence below keeps its original setting and cannot establish
an xhigh speedup. The CPU template/configuration receipt is retained in
`implementation/qwen_xhigh_setting_cpu_receipt.json`.

The intermediate-stage31B embedding cleanup freed2.625GiB on each of four
stages,10.5GiB total, and increased native KV capacity from144653 to175010
tokens at the same memory fraction. It remains disabled: the stopped full-quality
attempt retained996 completed math pairs,966 correct on each side, with one
stock-correct loss at original zero-based GSM8K index831. The paired gate fails
despite equal totals. Configuration, prompt and checkpoint provenance match;
independent engine variation prevents attributing the loss to memory cleanup.
See `implementation/large_pp_memory_full_quality_v1_partial_audit.json` and the
retained partial attempt in `large_pp_memory_full_quality_v1_partial/`.

Native Qwen FP8 output tiling passed80 represented-operation checks. The corrected
medium one-engine eager diagnostic passed all72 frozen token/top-k/logprob pairs
and measured roughly7–8% faster warm turns against conservative native controls.
The earlier v2 callable RPC shadowed the worker flag and is explicitly invalidated;
only v3 verifies the effective selector on all six underlying workers. These are
medium diagnostic results, with no production CUDA-graph or task-quality claim.
The xhigh rerun preserves the gates and additionally saves activation tensors
and scales; older numerical readouts alone did not retain those tensors.

Stock timing is complete: 63 samples (three repeats across three shapes and seven engines), with zero preemptions. All seven separate chat/logprob cohorts are present and finite. The later PP6 profiler crashed; its job remains failed and its partial traces are retained on the artifact disk. No optimization has passed full model quality qualification.

Installed vLLM 0.30.0, Torch 2.13.0+cu130. Original local E2B BF16 and 31B compressed-tensors group32 W4A16 QAT checkpoints, BF16 KV, 32,768 combined-token limit. All comparisons reserve physical GPUs0–5 and exclude GPU6. No checkpoint or live serving configuration was changed.

## Stock speed

Wall throughput includes prefill and scheduling; each request generates 128 tokens. E2B uses six independent replicas, while 31B uses six pipeline stages. Throughput is total output divided by actual makespan, then the median of three repeats.

| Model/layout | Prompt tokens/request | Global concurrency | Output tokens/s |
| --- | ---: | ---: | ---: |
| E2B DP6 | 1,024 | 6 | 951.0 |
| E2B DP6 | 4,096 | 36 | 2,531.0 |
| E2B DP6 | 31,488 | 6 | 246.9 |
| 31B QAT PP6 | 1,024 | 1 | 47.6 |
| 31B QAT PP6 | 4,096 | 6 | 116.3 |
| 31B QAT PP6 | 31,488 | 1 | 17.9 |

Short-prompt per-request E2B decode: 240.9–241.8 tokens/s on physical5090 GPUs0/1/5 and 164.2–164.8 on4090 GPUs2/3/4. Large PP6 short decode is54.3 tokens/s. Decode excludes prefill and the first generated token. Full per-card medians and exact raw replies are in `baseline_v5/`.

## Candidates

E2B native shared-KV fast prefill improves measured batch throughput about1.38× and long-context throughput about1.62×. Every card fails the frozen output/logprob screen, so this option remains disabled. Exact comparisons are retained in `native_small_gpu*_comparison.json`. These measurements cannot be credited to Mirage.

The first large native TP2/PP3 attempt fails before inference in `custom_all_reduce.cuh:164` with CUDA invalid argument. The completed NCCL retry disables that custom reduction path and supplies the successful timings below. The original failure remains retained.

The first Mirage screen rejected the failed outer profiler receipt before CUDA. The second passed an independently hashed audit of all stock measurements, then failed to find nvcc before executing a Mirage kernel. Both attempts and source snapshots are retained. The corrected v3 screen completed successfully on physical GPU0 SM120 and GPU2 SM89, using explicit CUDA compiler paths, isolated z3, and the same Torch package as vLLM. All preliminary projection numerical/stream gates passed. Cast-preserving Gemma norms have zero native BF16 mismatches in the retained cases; legacy rounding differs on1930/9216 and7433/32256 elements. These are operation checks, not model qualification.

Mirage SM89/SM120 portability, current-stream launches and cast-preserving Gemma RMSNorm patches are in `benchmarks/training_perf/`. Projection tiling explores actual merged E2B MLP shapes; the original down projection has 24 CTAs versus 128/170 SMs. The completed tuning stage compiled and executed all 38 cases, including full BF16 output heads, on both architectures. All passed the frozen operation numerical/stream screen. Three E2B shapes passed the 1.1x cold-operation admission threshold on SM120; none passed on SM89. Full output heads use four independent output-column partitions to respect Mirage's graph allocation limit while preserving every complete dot product. The initial unpartitioned 31B CPU compilation crash is retained.

`gemma-vllm-mirage-sequence-20261015-v1` completed successfully in 1,853.5 seconds, with 198 additional timing samples covering stock-before, guarded actual vLLM Mirage inference, weighted PP6, NCCL TP2/PP3 and stock-after. Its Mirage worker preserves original packed QAT methods, weights and non-B1 execution, and records untimed actual-activation numerical checks after each timing cohort. The earlier unlaunched standalone recipes were withdrawn with receipts.

The Mirage model trial is about 1% slower on the 5090s for short/long B1 and effectively unchanged for batches. The six-card aggregate remains limited by native 4090 replicas. All 495 retained actual-activation projection checks pass the preliminary numerical limits; errors against represented-input FP64 are nearly identical to native, with some BF16 output differences. This candidate remains disabled because component wins did not produce a model speedup.

| 31B candidate | Short tokens/s | Batch tokens/s | Long tokens/s | Ratio to matched stock (short/batch/long) |
| --- | ---: | ---: | ---: | --- |
| Stock PP6, before | 47.59 | 116.42 | 17.86 | 1 / 1 / 1 |
| Weighted PP6 | 51.99 | 105.44 | 18.90 | 1.092 / 0.906 / 1.058 |
| TP2/PP3, NCCL | 68.71 | 135.36 | 19.47 | 1.444 / 1.163 / 1.090 |

These native topology results are performance evidence only. All candidates fail the original frozen output screen; quality qualification remains open. Stock-after speed stays within 0.6% of stock-before, while native mixed-chat outputs also vary. No optimization has been promoted.

The corrected fixed-scheduling/profile run completed with exact within-engine native B1/B3 repeats on all six GPUs. Its fresh-engine GPU0 comparison still differs, with profiling configured only in the first phase; this confound is recorded and future probes enforce matched instrumentation. The original matched unprofiled before/after sequence already demonstrates native variability. In the instrumented GPU0 trace, selected projection kernels save about0.60ms across15 decode steps, while the whole device interval is0.13ms longer. These traces explain why component gains cannot establish an inference gain; they do not replace the uninstrumented timings.

A separate three-replica QAT fit trial on the5090s loads18.4GiB of model weights, but fails before inference because the unchanged80% memory budget leaves3.63GiB for a required6.42GiB 32K KV allocation. The completed92% retry uses the same raised budget for both layouts and preserves weights, BF16 activations/KV and context. With matched global concurrency3/6/3, DP3 measures179.44/169.07/23.59 versus PP6's120.00/123.93/24.01 short/batch/long tokens/s. Ratios are1.495/1.364/0.982; the long-context regression prevents a general recommendation. This cohort differs from the original large-model baseline's global1/6/1.

The fresh E2B stock-before control reproduces all timing-scenario greedy outputs and speed to approximately 1%, but its mixed chat/logprob cohort also fails the original frozen screen. Chat differences cannot be attributed to an optimization from this evidence alone. No quality threshold was relaxed.

Completed paired32+32-example functional screens have zero stock-correct losses. E2B math is29/32 in both runs, coding25/32 native versus27/32 fast prefill. 31B stock PP6 and TP2/PP3 each score31/32 on both tasks. Full paired checks use1,319 GSM8K,164 HumanEval and18 synthetic retrieval examples. Retrieval covers near1K/4K/31.5K prompts and record positions10/50/90% with two seeds. The paired gate rejects any newly incorrect example, even if aggregate accuracy improves.

**Full E2B fast-prefill quality fails.** Native versus candidate scores are1131/1319 to1127/1319 math,131/164 to128/164 coding,18/18 in both for retrieval. Fifteen stock-correct examples become incorrect (11 math,4 coding). All18 retrieval outputs are token-identical. Math reaches the shared512-token cap in92/96 cases; coding reaches1024 in8/8 cases. These are bounded-generation results, not claims about uncapped quality. Fast prefill stays disabled; the small screen did not predict the full result.

**Full31B TP2/PP3 quality also fails.** Math totals match at1279/1319, coding falls160/164 to159/164, and retrieval remains18/18. Two stock-correct examples become incorrect: GSM8K index831 and HumanEval index130 (original zero-based dataset indices, not SWE task numbers). Matching math totals hide a paired regression. This candidate stays disabled. The staged common-input QAT numerical qualification is not launched for a candidate that already failed the functional gate; its source, CPU reference tests and unlaunched recipes remain retained.

An additional native batch-shape probe uses retained real E2B layer15 activations and original checkpoint weights, comparing B1/B2048 against represented-input FP64 onSM120/SM89. All four operation cases pass preliminary tolerances, with relative L2 errors0.0016–0.0022. BF16 values differ with batch shape alone. This does not isolate a full-model first divergence or prove task quality. The frozen output screen remains failed.

The native TP1/PP3 and TP1/PP2 screen was interrupted by a host reboot after stock PP6 and PP3 completed. With original global1/6/1 work at80% memory, stock short/batch/long is47.59/124.00/17.86 versus PP3 60.25/115.38/16.85 tokens/s. PP3 improves short by26.6% but regresses batch/long; its frozen output screen also fails. PP2 completed only short/batch (~59.98/101.16), with long/quality incomplete. The interrupted job has an explicit unknown-exit reboot receipt; all partial evidence is preserved. No further pipeline quality run is admitted.

The initial Mirage trial includes activation-copy instrumentation. A separate fresh native-before/copies-off/copies-on/native-after ablation completed in809.0s with216 timing samples. Short/batch/long cluster tokens/s are949.53/2533.08/247.20 before,950.61/2541.78/247.39 copies-off,949.70/2535.85/247.24 copies-on,949.40/2537.74/247.30 after. Copies-off differences are at most0.35%, while5090 native short rates drift about1%. Long per5090 B1 remains slower than native. No useful fleet speedup is established. Arithmetic/selected kernels are unchanged; copies-off has no fresh activation numerical evidence. Original audited timings and failed screens remain intact. NativeGPU2 short/batch timing outputs also vary in these fresh controls.

Raw profiler/tensor/cache artifacts stay under `/alex/gemma_swe_artifacts/`; retention manifests contain paths, sizes and hashes. Source snapshots, model calls, outputs, failures and receipts here are retained evidence, not training inputs.

The user expanded the same quality-preserving investigation to `Qwen/Qwen3.8-27B-FP8`, with MTPk4 and medium reasoning held fixed. The official checkpoint is pinned to017b9c7af6b5689d5dd426a76e0bc077eb5ca20a; the existing local Qwen model is BF16 and is not substituted. All81 official files, including66 weight files and the MTP head, passed size/SHA256 verification. The separate stock baseline starts but fails in the default CUTLASS block-FP8 warmup on the4090 stages; the native backend fallback is being investigated. Its harness retains the medium-thinking chat template, BF16 KV,32K common comparison ceiling and positive four-position MTP execution/acceptance metrics, with separate greedy and official thinking-sampling modes. No Qwen timing or quality result is claimed yet.

Qwen startup compatibility: the default CUTLASS block-FP8 warmup fails onSM89;
a native Triton-FP8 retry reaches GDN prefill, where automatic FlashInfer
selection also fails onSM89. Both failed jobs and fatal-error stops are retained.
Installed platform capability queries default to visible device0, which is a5090
in every rank, explaining the incompatible choices on4090s. The v4 compatibility
baseline explicitly selects installed native Triton FP8 and Triton/FLA GDN, with
original FP8 values/scales/dynamic activation quantization, FP32 SSM state,
BF16 KV, MTP4 and medium thinking. This is a compatibility baseline, not a
measured optimization over a successful default run. The fallback CPU contract
check passes; total distinct focused CPU checks are81.

The compatible Qwen PP6 baseline completed successfully in459.6s:18 timings,
zero preemptions, all six natural-EOS probes finite and with closed thinking.
Short/batch/long output tokens/s are55.16/161.75/28.17 greedy and61.67/150.40/27.66
with official temperature1/top-p.95/top-k20 sampling at seed42. All three repeats
match token-for-token within each of these fixed-seed cohorts. Per-sample MTP
draft/acceptance counters are positive and expose all four positions; accepted
fractions span51.2–74.7% greedy and60.8–65.7% sampled. Fixed-work timings generate
128 tokens and include prefill/scheduling and reasoning. They do not measure
final-answer completion latency or establish general task quality. A separate
profile now measures actual target/draft work before an optimization decision.

The separate Qwen profile completed in338.4s with12 CUDA traces across six
ranks and both prompt lengths. The native profiler repeats its first `short`
filename prefix; the retained chronological association, original calls and
completed outputs identify the two cohorts. FP8 projection sums on4090 stages
are longer than comparable5090 stages, with substantial pipeline NCCL waiting.
Overlapping kernel sums and busy time are not useful MFU. The native TP1/PP3
comparison on5090s0/1/5 and its PP6-after control both completed their worker
measurements before a comparison-parser failure. The
[closed recovery audit](../adk_inference_20m_20261016/preparation/qwen_prior_PP3_closed_timing_audit_v2.json)
checks155 retained files and reuses54 timings. Medium-setting greedy rates are
63.64/197.23/24.74 and sampled62.00/178.02/22.54 tokens/s. Long prefill is2.53s
versus1.83s; long decode is about equal greedy and11.5% slower sampled. Candidate
and freshnative both fail the frozen output screen, with different MTP work;
these rates are descriptive. The old medium result does not qualify current
xhigh/eager/API serving. The original failure stays retained; nothing is promoted.

The original MTP fusion FC tensor is BF16[5120,10240], whereas most MTP attention
and MLP projections are FP8. `inference_qwen_mtp_fc.py` uses only that original
BF16 tensor, with five CPU-compiled SM120 tilings and a bounded represented-input
FP64/hot/cold operation screen completed on physical5. All five tiles passed
the operation numerical/stream checks, but the best cold ratio was only1.047x,
below the1.1x model-admission threshold. No FP8 conversion or model
hook is introduced. Synthetic input checks do not establish actual-activation
or full-model quality. The full Qwen architecture remains unsupported by the
pinned Mirage full-model builder.

## Dynamic32K tool-history workload

The user prioritizes20–26K prompts, mixed with shorter requests, growing through
tool turns under a32,768 combined-token ceiling.64K/128K/256K are separate future
stages. New nativeAPC baselines replay three consecutive real actor calls in
six distinct mini-SWE-agent sessions, without padding/truncation. Actor history
alone is rendered; verifier/reference files are never model inputs. Exact token
IDs, source hashes and canonical task numbers are in `implementation/tool_replay_*_v1.json`.
Each model uses its own official tokenizer/template. E2B keeps session affinity
across six replicas; larger models useTP1/PP6. OfflineMP0 fixes admission order.

| Model | Cache-cleared median TTFT, follow-ups1/2 | Native warm median TTFT | Warm reused input, follow-ups1/2 |
| --- | --- | --- | --- |
| E2B DP6 |1.18s /1.20s |0.049s /0.033s |93.9% /98.0% |
|31B PP6 |6.53s /7.09s |1.75s /1.44s |94.2% /97.8% |

Each policy has18 natural-EOS requests with a2048-token output allowance,
reduced if necessary to fit32K. Both models have zero preemptions. E2B has two
output-limited calls in every policy;31B has none. Cold-before/after match all18
outputs within each model. Warm matches14/18 E2B and15/18 large outputs, so this
is not an exact-output pass or task-quality qualification. NativeAPC is part of
the serving baseline and cannot be credited to Mirage. Natural generated work
differs: E2B8147/8171/8147 tokens, large5072/5062/5072, for before/warm/after.
Summed fleet generation spans are42.14/38.67/41.83s and102.16/74.37/101.75s;
these are measured replay latency, not equal-work throughput gains. No tools
execute during replay, and new replies do not replace saved later histories.

The31B startup paused in communicator initialization before resuming by itself;
it completed successfully. No worker was interrupted. The warnings and startup
duration remain recorded. NativeQwenAPC/MTP4/medium replay is running, with
cache-cleared controls and original temperature1/top-p.95/top-k20 sampling.
Installed Mamba cache lookup ignores `drop_eagle_block` and its coordinator
compensates explicitly; upstream cache/retention reports warrant separate
quality investigation, not a blind one-line patch or an assumed failure.

Two further bounded candidates are distinct from these baselines. A CPU-tested
31B worker can release tied embeddings on intermediate pipeline ranks only,
preserving all active parameter metadata and native kernels; it is not yet GPU
qualified. A nativeFP8 operation screen tests original target-MLP weights on
SM120/SM89 with smaller M/N tiles, unchanged K128 accumulation and scale lookup.
It requires full native BF16 equality plus FP64 checks before model admission.
The missing tuned configurations observed in live logs motivate that screen;
it is not a Mirage optimization or a quality result.
