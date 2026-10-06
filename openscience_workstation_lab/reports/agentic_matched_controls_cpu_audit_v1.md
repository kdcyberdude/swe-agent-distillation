# Agentic BF16/FP8 comparison controls and capacity

CPU-only audit on 2026-09-30. [Collector](../adapters/agentic_matched_controls_cpu_audit_v1.py) ran with CUDA hidden using system Python; [machine-readable evidence](../experiments/AGENTICMATCHEDCONTROLSCPU1.json), SHA-256 `446136d2022974b9688c12e65d459715a785629ac48ec21aa8ee34583984a89a`, pins the collector, installed source, checkpoint headers, and all 24 historical result hashes. It reads no tensor values and authorizes no GPU job.

## Historical control gaps

All 24 frozen baseline results passed their saved SHA checks and retain canonical task numbers. Their generation-control records distinguish an absent field from an explicit null:

| Control | Frozen first24 records | Current FP8 screen |
| --- | --- | --- |
| Requested endpoint | 24 use localhost port8006 | localhost port8036, owned episode server |
| Server configuration linked by saved SHA | Only #24 `fastapi_14512` | exact launch manifest/source snapshot and owned invocation |
| Sampling, step and tool-timeout fields | Absent in all 24 | sampling overrides null, max_steps null, tool timeout None |
| Episode-timeout field | 14400 in 3; absent in 21 | prospectively enforced 14400 seconds |
| Historical saved server witnesses | PP3 GPUs0/1/5, RTX5090, utilization0.94, max_num_seqs8, prefix caching enabled | PP3 GPUs2/3/4, RTX4090, utilization0.85, max_num_seqs1, prefix caching not explicitly enabled |

Even #24's linked server snapshot declares port8000, while its result requested port8006. The hash proves which snapshot was saved; it does not establish that this configuration served that endpoint. The timestamped top-level server files are separate historical witnesses, not episode-specific attestations. The pinned model generation file declares temperature1, top_p0.95 and top_k20; this alone cannot prove historical effective server sampling.

Therefore keep the existing first24 BF16 results and the current FP8 one-shot screen as observed operational evidence with these limitations. A BF16 failure becoming an FP8 success, or differing durations, cannot identify an intrinsic precision effect under these controls.

## Optimistic BF16 memory under the installed loader

The checkpoint has 1184 BF16 tensors totaling 54,713,457,120 tensor bytes. The installed Qwen3.5 constructor creates embeddings and the vision tower on each PP stage in this default multimodal layout; only the last stage creates the LM head and final norm. The audit executes the installed `get_pp_indices` function on CPU with the partition override unset. PP3 assigns layers0–20,21–42,43–63 and respectively5,5,6 full-attention layers. Tensor parallelism is1, there is no offload, and KV storage is BF16.

One full-attention layer needs `2 (K,V) × 4 KV heads × 256 head elements × 2 bytes = 4096 bytes/token`. At262144 tokens that is1 GiB per full-attention layer. Weight padding, dtype expansion, recurrent state, block rounding, CUDA graphs, workspace, allocator overhead and runtime activations are omitted. These are layout estimates from headers and source, not measured peak allocations.

| PP3 stage | Checkpoint weights GiB | Weights + one32768-token KV GiB | + one65536-token KV GiB | + one262144-token KV GiB |
| --- | ---: | ---: | ---: | ---: |
| 0 | 18.116 | 18.741 | 19.366 | 23.116 |
| 1 | 18.830 | 19.455 | 20.080 | 23.830 |
| 2 | 20.463 | 21.213 | 21.963 | 26.463 |

The observed selected 4090 capacity is 24564 MiB (23.988 GiB). Thus the last default BF16 PP3 stage plus a 262144-token BF16 KV cache already exceeds physical capacity under this layout. With the campaign's 2 GiB reserve, the available budget is 21.988 GiB; the 65536-token lower bound leaves just 0.025 GiB before omitted overhead. The 262144-token layout is excluded on these three 4090s under the stated assumptions; 65536 remains unqualified with negligible overhead headroom. This does not exclude different PP partitioning, more GPUs, offload, a different cache dtype, or shorter context.

The selected 5090s have 32607 MiB (31.843 GiB) each. Their worst PP3 lower bound of 26.463 GiB leaves 3.379 GiB after a 2 GiB reserve. That makes three 5090s the first prospective common hardware candidate; it does **not** prove a server fits. The audit also evaluates default PP6: stage lower bounds at 262144 range 12.324–15.672 GiB before omitted overhead. A common six-GPU configuration is a separate fallback requiring qualification and an exclusive lease.

The [official cache documentation](https://docs.vllm.ai/en/latest/api/vllm/config/cache/) confirms the meaning of KV dtype `auto`; the [parallelism documentation](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/) describes PP layer partitioning. Exact numerical estimates above use the installed, hash-pinned source rather than a changing documentation version.

## Requirements for a future matched comparison

Before any comparison launch, freeze one shared configuration for both BF16 and the qualified FP8 arm: identical GPU UUID/order and PP partition, context, KV dtype, maximum sequences, memory utilization, prefill/graph settings, prefix-cache policy, parser/template/thinking behavior, exact harness/reset/verifier sources, output/episode/tool limits, sampling and task seeds. Save actual forwarded request controls and server effective defaults; a null sampling field is insufficient. Run the arms sequentially on uncontended hardware and use a fresh reset and output directory for every task.

First qualify both representations under that common configuration with owned model/source attestation, explicit sampler receipt, a completed tool action, an actual long prompt and measured memory/headroom. A failed memory or protocol gate is an integration outcome; preserve it and revise a separately versioned configuration before starting task comparisons. Do not adapt configuration using task success. Hardware, server limits and source hashes must be frozen before the first paired task outcome.

The existing reviewed FP8 screen continues unchanged through its24 task slots. The future matched configuration, executable adapter, seeds and independent review remain unprepared; this report neither selects the240-repeat representation nor authorizes any of those repeats.
