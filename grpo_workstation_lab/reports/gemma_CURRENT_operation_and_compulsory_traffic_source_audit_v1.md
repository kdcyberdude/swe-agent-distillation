# CURRENT operation counts and compulsory traffic

CPU/source analysis for the exact P4/group-5 workload. This counts mathematical matrix work and explicit source transfers; it does not measure the running FAST2 job or predict its complete elapsed time. The pure standard-library [estimator](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/gemma_CURRENT_operation_count_model_v1.py), [integer counts](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/gemma_CURRENT_source_operation_counts_v1.json), and [source/assumption record](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/gemma_CURRENT_operation_and_compulsory_traffic_source_audit_v1.json) retain exact input/source SHA256s. No model, checkpoint, gradient, token or logprob payload was read.

## Input and arithmetic conventions

The [corrected token-free shapes](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_CURRENT_group5_token_free_operation_shapes_v2.json) contain 140 real calls plus four two-token, zero-advantage padding calls: **715,985 full decoder tokens and 48,242 scheduled action tokens** (real totals 715,977 and 48,238). There are 24 rounds on each rank; real call counts are `[24,24,23,23,23,23]`. Maximum sequence length is 8,534. The policy forwards the full combined IDs; selected head rows use preceding positions afterward. The earlier minus-one decoder inference is preserved as an error in shapes V1. [Actual loss source](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/resum_grpo_training_native_value_v1.py:134).

The [small model config](/home/kd/Desktop/proj/gemma_swe/models/gemma-4-31b-it-qat-w4a16-ct/config.json) has **60 decoder blocks**, 50 local and 10 global; 61 counts FSDP wrappers including the root. Hidden width is 5,376, MLP width 21,504, vocabulary 262,144. Local attention is Q32/KV16/D256/window1024; global is Q32/KV4/D512. Global K supplies V, so there is no additional physical global V projection. Rank-32 LoRA targets 60 Q and 50 V projections: 43,827,200 trainable elements.

One multiply-add counts as two FLOPs. PFLOP means 10^15 operations, TB means 10^12 bytes. BF16 matrix work retains FP32 accumulation; W4 is storage, not structured sparsity. The frozen input VJP is the current dense BF16 STE surrogate, not an exact derivative of native quantized forward.

## Matrix work on the existing source path

| Matrix category | Count across the scheduled workload |
| --- | ---: |
| Direct frozen native Marlin forward | 76.150062 PFLOPs |
| Frozen full dense BF16 input VJP | 41.811587 PFLOPs |
| Direct LoRA forward | 0.062759 PFLOPs |
| LoRA backward | 0.125026 PFLOPs |
| Selected head forward | 0.135974 PFLOPs |
| Selected head checkpoint replay | 0.135974 PFLOPs |
| Frozen head input VJP | 0.135974 PFLOPs |
| **BF16 subtotal before decoder/nested replay** | **118.557355 PFLOPs** |

For a frozen `[N,K]` projection on S rows, forward/input-VJP each costs `2*S*N*K`; frozen weights have no `dW` GEMM. LoRA forward costs `2*S*r*(K+N)`, backward `4*S*r*(K+N)` when both parameter gradients and input gradient are needed. First-layer frozen embedding/norm output has no input gradient: its frozen Q/K/V VJPs are skipped, and Q/V LoRA parameter gradients remain. This eligibility follows the source; actual invocation counters should confirm it. [Native autograd](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py:160), [BF16 LoRA](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py:13).

Native forward computes the **entire fused group before slicing**. Local Q/K/V independently compute the same full QKV group; global Q/K compute a group containing Q/K/K. Gate/up independently compute both outputs. This creates **34.212347 PFLOPs** of direct forward work above the physical-projection mathematical count of **41.937715 PFLOPs**. Those two counts distinguish the existing implementation from a possible algorithmic lower floor. The optional paired-forward component does not establish whole-model admission. [Full native call](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py:138), [group selection](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py:211).

With C=`ceil(S/1024)`, direct native calls are `290*C+120` per case: **241,160 total**, excluding replay. Direct full-group invocations require at least **35,660,664,668,160 logical W4 weight-value conversions**, corresponding to **20.059124 TB** of packed/scales operand visits at `9*N*K/16` bytes per group. These are logical call/dequant counts; actual Marlin tiles may repeat dequantization, and caches determine GDDR/L2 traffic. They are not measured DRAM bytes.

Whole decoder, Q/V, norm and MLP use **nonreentrant checkpointing**. Exact nested early-stop replay prefixes are not established by a blanket training multiplier. They add forward work beyond the table. The selected action head has a separate 128-row checkpoint and full-vocabulary BF16 GEMM, BF16 softcap, then FP32 log-softmax; independently captured native-score auditing does not perform another transformer forward. [MLP checkpoint](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py:19), [whole-layer enable](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py:306), [head](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_bf16_softcap_logprobs_v1.py:17).

## Attention work and CPU drains

For each query tile `[a,b)` with m=`b-a`, key length is `L=b` globally and `L=b-max(0,a-1024+1)` locally. Define `R=sum(m*L)`. Active causal edges are `S*(S+1)/2` globally and `1024*S-1024*1023/2` locally once S exceeds 1,024. Source uses an explicit mask and FP32 efficient SDPA; masks do not establish the actual number of executed/padded matrix tiles.

| Attention matrix category | Logical FP32 dot work |
| --- | ---: |
| Direct forward, `4*heads*D*R` | 3.769856 PFLOPs |
| Explicit V8 inner forward replay | 3.769856 PFLOPs |
| Efficient backward nominal five-product rectangle envelope | 9.424639 PFLOPs |
| **Submitted rectangle nominal total** | **16.964350 PFLOPs** |
| **FW + VJP active-edge mathematical minimum** | **7.498638 PFLOPs** |

The pinned efficient kernel uses FastF32, requiring three TF32 products per logical FP32 matrix product; the nominal rectangle total corresponds to 50.893049 PFLOPs of that product work before instruction/padding/SFU overhead. The active-edge floor and rectangle envelope are separate models. Actual block skipping, QK recomputation, padding and replay require counters. Original V8 performs **370,560 complete head4 inner forward/gradient calls** plus 185,280 direct head8 forward SDPA calls, excluding outer replay. [Inner FP32 kernel](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v4.py:15), [V8 loop and drains](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py:26).

Original attention explicitly transfers **3.147794 TB FP32 KV gradients + 0.821149 TB BF16 Q gradients D2H**, then **1.466337 TB final BF16 Q/K/V gradients H2D**. CPU KV accumulation performs 786,948,587,520 FP32 additions and 9.443383 TB of logical read/read/write accesses. CPU caches can reduce external DRAM traffic; the logical accesses must not be relabeled measured DRAM. Saved activation offload/reload is additional and uncounted. Four streams preserve these bytes and ordered additions; they overlap complete calls, not change the head4 mathematics.

## Host operands, FSDP and optimizer

The shared dense backing is **58.573455 GB**; the prepared 240-group backing is **16.535716 GB**. Assuming actual current-layer MLP reuse across every 1024-row chunk, dense VJP weight H2D is **13.581114 TB**, versus **39.717207 TB** with per-VJP staging. Retaining exactly three MLP operands per layer costs 693,633,024 GPU bytes; Q/V staging remains chunk dependent. Prepared forward groups require at least **2.381143 TB** of unique once-per-case H2D under current-layer/norm release, with replays/evictions potentially adding traffic. Current copy/hit/clear counters must confirm the reuse assumption. [MLP cache source](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_native_marlin_shared_host_mlp_dense_cache_v1.py:78).

Default six-way Shard0 padding expands LoRA to 46,202,880 elements. The source two-unshards-per-case model gives an original full-parameter gather payload of **58.673471 GB per sweep** versus **95.069232 MB** when the shared factory excludes the 410 frozen matrices. Each rank's additional receive information across 24 rounds is respectively **2.346939 TB** and **3.802769 GB**. Trainable reduce-scatter input is 92.405760 MB per round; ring receive information is 1.848115 GB per rank across 24 rounds, with equal send traffic under that algorithm. Actual NCCL algorithm/staging/overlap is not inferred from information sizes. [Original wrappers](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py:69).

The sole AdamW step updates 43.8272 million logical LoRA elements, not the frozen 31B base. Optimizer dtype/casts, state payloads, export/reload, checks and fresh restoration belong in the complete cycle clock, even though their matrix counts are small. Direct pointwise counts include 0.924 trillion FP32 MLP GELU/product elements, 1.661 trillion norm activation elements and 12.646 billion full-vocabulary log-softmax elements. SFU/reduction instruction cost is not priced as ordinary tensor FLOPs.

## Hardware bounds and the remaining measurements

The saved [passive inventory](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_hardware_roofline_passive_inventory_v1.json) maps 5090 to ranks 0/1/5 and 4090 to 2/3/4; all six negotiate **PCIe Gen4 x16**. Its coding-rate upper bound is 31.5077 GB/s **per direction before protocol overhead**, with shared host/root-complex cuts unknown. Nominal dense BF16/FP32-accumulate rates 209.5/165.2 TFLOP/s are reference boost rates. Reported clocks exceed nominal boosts, so those rates are not an absolute hardware cap. A clock-dependent model uses `512*SM*clock` BF16 FLOPs/s and `256*SM*clock` TF32 FLOPs/s; sustained rates remain unmeasured. [NVIDIA Blackwell specifications](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), [NVIDIA Ada specifications](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf).

The original isolated backward trace has a four-CTA grid: such a call can use at most four SMs, and four independent calls raise the bound to at most 16. Binding that grid, FastF32 instruction class or full-card tensor utilization to the CURRENT run still requires its actual kernel trace. A hardware roof also needs shape throughput, clocks, cache/memory/copy rates and dependencies. [Roofline model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf).

### Apply actual rates by phase and shared cut

For a particular node with an identified arithmetic path and traffic scope, use:

```text
L_node = max(F_BF16/P_BF16, F_TF32_physical/P_TF32,
             bytes_GDDR/BW_GDDR, bytes_H2D/BW_H2D,
             bytes_D2H/BW_D2H, bytes_host_DRAM/BW_host)
L_DAG >= max(max_path sum(L_node), max_resource work/rate,
             max_shared_cut bytes_across_cut/BW_cut)
```

The architectural version is conditional on the permitted clock envelope, correct instruction/byte counts and resource limits. A measured achieved rate substituted into the same equations makes a **calibrated target/model**, not a universal mathematical lower bound: another kernel may exceed that sample. Keep BF16, three-product FastF32, SIMT/SFU and transport rates separate. Mixed tensor instruction classes share issue resources; a dependency ledger must account for that contention rather than assume both peaks simultaneously.

Use exact per-rank/per-case rows. Where the traced 24-round collective schedule enforces round completion, model `sum_round max_rank(L_rank,round)`; otherwise retain the observed cross-round dependency graph instead of assuming a barrier. A per-GPU H2D floor can use its total bytes/rate. An all-six host/root-complex cut uses the **sum** of bytes crossing that shared cut. Directional rates can overlap only where dependencies and hardware allow. The saved explicit copy path, CPU KV add and final returned-gradient copy are serial dependencies; four stream calls do not remove ordered CPU drains. Add actual once-only build/load, update/export, original fresh restoration and teardown nodes. No unconditional numeric complete-cycle physical minimum follows while these replay/phase gaps remain.

### Concrete next source targets

1. **Measure the remaining attention drain/grid cost first.** There are 370,560 complete inner calls, 3.969 TB explicit D2H, 1.466 TB returned-gradient H2D and 786.949 billion ordered CPU KV adds. Compare actual kernel, synchronous-copy and CPU-add time with the trace's achieved bandwidth/shape roofs. This distinguishes remaining low CTA parallelism from copy/CPU serialization. Preserve head4 arithmetic and ordered additions; four streams are already the current candidate, and more overlap is not admitted by this report.
2. **The smallest already evidenced forward target is paired MLP full-group reuse.** Replacing two identical gate/up group calls by one removes **19.865234 PFLOPs and 46,320 direct native launches** on these exact rows before replay. Its component byte proof exists separately; CURRENT full-gradient/state qualification remains necessary. This removes direct source work rather than asking a new GEMM kernel to run existing duplicate work faster. Q/K/V duplication accounts for the remaining 14.347113 PFLOPs, but intervening norms and lifetimes make it a larger seam.
3. **Price residual dense staging before proposing another cache.** The ideal existing MLP-cache model's 13.581 TB consists of **6.358 TB chunked Q/V + 1.230 TB K/O + 5.993 TB once-per-case MLP**. Hypothetical Q/V retention across their chunks could remove at most **5.172 TB**, but norm-release ordering, cache lifetime and short/current capacity need separate proof. Compare actual copy time to the all-six measured cut before prioritizing this change. The existing MLP cache already removes 26.136 TB from the uncached source model.
4. **Use phase time to bound the reward.** If setup/export/fresh dominates after backward improvements, further inner-kernel work cannot remove that fixed phase. The original full frozen FSDP gather was already removed by the shared factory; its old multi-TB payload is not remaining FAST2 communication. Optimize only a measured dominant critical-path term, with its attainable complete-cycle saving bounded by that term's share.

After CURRENT naturally closes, ROOT's smallest useful profiling plan is:

1. Count original native forward/SDPA/replay/cache-release and DMA/collective events with a bounded trace, outside the accepted elapsed timer.
2. Profile one representative original BF16 VJP and global/local head4 call on one 5090 and one 4090: executed shapes, grids, actual clocks, tensor/SFU utilization, GDDR/L2 bytes and spills.
3. Use separately owned single/all-six transfer and original-sized collective calibration to measure PCIe/host shared cuts. Pageable staging and synchronization remain part of the existing transfer path. [CUDA transfer guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device).
4. Merge those measurements with per-rank/per-round counts and actual setup/update/export/fresh/teardown clocks. The hardware-roof addendum is owned separately by the cost-analysis agent; this count artifact makes no numeric fastest complete-cycle claim.

Original six-cycle/36-rollout proof, internal two-cluster quality limits, method/STE deviations, original 32768 capacity and stock no-P2P scope remain unchanged. This short CURRENT workload does not qualify the changed fast pipeline at 32768, serving/collection elapsed, patched P2P, or useful megakernel speed.
