# Native31B low-M decode: source-derived critical path (v2)

**No actual GPU critical-path profile exists yet.** The table below gives exact logical operation geometry/bytes from the original config and installed source, not measured HBM traffic or launch counts. No CUDA/model/DSO payload was accessed. The companion JSON pins sources, retained hardware metadata and all arithmetic; CPU43/source-only preparation stays below1GiB/180s/32MiB source.

## Current actor switches matter

Retained actual `RESUMHEADPP1M2CACHE11A/manifest.json` argv has **no `--enforce-eager`**, sets `inductor_compile_config.emulate_precision_casts=true`, and explicitly sets both RMSNorm IR priorities to **`native`**. This is not `_C.rms_norm`. Native IR casts normalized FP32 values to BF16 **before weight multiplication**, whereas the CUDA C operation used by the norm-fusion screen rounds after multiplying. Thus root's reported byte-exact C-operation fusion and~2µs graph saving are useful operation evidence, not equivalence or gain for the actual compiled native-IR actor. Eager Python overhead also cannot predict graph throughput.

The QK-norm/RoPE feature defaults **OFF at all four installed optimization levels**, and the retained actor args do not override it. If enabled, its pass supports only D64/128/256 and **returns the whole pass when any attention layer has D512**; native31B's ten global layers can therefore prevent even the fifty local D256 layers from registering. This is a blocker to enabling a missing feature, not evidence an enabled fusion currently failed. Existing AddRMSNormFusionPass is gated on the Transformers backend and other fusion flags; it is not automatically applied to the built-in Gemma4 implementation. Ordinary Inductor fusion remains possible. Actual compiled source/graph coverage must come from the forthcoming actor profile.

## Dominant logical bytes

H5376/I21504,60 layers:50 local D256/KV16/window1024,10 global D512/KV4/full32K. Q heads32. Native W4 group32 plusBF16 scales costs9/16 byte per matrix weight; no model reformatting is proposed.

| Operation | Local layer bytes | Global layer bytes | Source calls/step |
|---|---:|---:|---:|
| QKV W4+scales |49,545,216|61,931,520|60|
| O W4+scales |24,772,608|49,545,216|60|
| Merged gate/up W4+scales |130,056,192|130,056,192|60|
| Down W4+scales |65,028,096|65,028,096|60|
| Useful BF16 KV read at32K decode |16,777,216|268,435,456|60 attention API calls|
| New-token KV write |16,384|8,192|Backend-dependent|

Across all layers, transformer linear weights/scales total**16.536GB**, of which MLPs are**11.705GB**. The tied unquantized vocabulary head adds**2.819GB** per logical full-weight read. Useful KV reads add**3.523GB** at32K, assuming local attention only fetches its1024-token window and each KV is fetched once per layer. This produces a conditional**22.878GB/M1** streaming envelope, not measured DRAM bytes: caching, grouped-head rereads, split attention and kernel overhead may change traffic. Dense head logits are524,288B BF16 or1,048,576B FP32 per request; actual head dtype must stay unchanged.

The source has240 transformer linear calls,420 norm calls,60 RoPE calls,60 activation calls,120 residual adds and60 scalar multiplies per step, excluding final norm/head/sampler and LoRA branches. These are **not CUDA launch counts**. Each attention call may split into several kernels; compile can fuse source operations.

`num_kv_shared_layers=0`: this31B model has no cross-layer KV sharing. M2's single shared backing allocation does not imply repeated layers or independent requests use identical KV tensors. GQA groups are2 local/8 global, so per-KV-tile reuse across query heads is the relevant attention-kernel opportunity. Actual backend selection and read amplification remain unknown. Source FlashAttention supports D512 only if FA4 is supported; no blanket SM89/SM120 backend assumption is warranted.

## TP1 versus TP2 on this host

Historical inventory:5090 GPUs0/1/5;4090 GPUs2/3/4; PHB pairs0–1 and3–4; mixed training-card pairs cross NODE paths. GPU6 is excluded. Host paths are Gen4×16 despite5090 device Gen5 capability. Current-boot native TP2 runtime on GPUs0/1 establishes peer access1, atomics0 and P2P/CUMEM, with all16 changing eager/graph cases passing. Actual small native captured reductions measured12.720–14.416µs. Older stock SHM/peer-unavailable receipts are historical and do not override this direct runtime evidence. This proves the primitive path, not actor TP2 fit or throughput.

TP2 is head-divisible:16 query heads/rank,8 localKV and2 globalKV/rank. Each O/down row-parallel projection then needs a reduction: **120 reductions/step**, each10,752B atM1 or21,504B atM2, plus vocabulary gather/all-gather. Their low-M cost is latency-sensitive. TP3 is not a valid ordinary head partition for32 query/16 localKV/4 globalKV heads.

Let `t0,t1` be measured per-rank sharded critical-path times, `A(M)` the measured10,752*M-byte pair all-reduce time, and `G(M)` the actual vocabulary gather cost. TP2 wins only when:

`max(t0,t1) + 120*A(M) + G(M) + extra_scheduling < measured_TP1`.

For illustration only, stream the22.878GB envelope once at retained nominal1792GB/s5090 and1008GB/s4090. One5090 gives12.766ms; equal two5090 sharding gives6.383ms before communication, leaving6.383ms or53.19µs/reduction **before** vocabulary/scheduling costs. A5090+4090 pair gives11.348ms, leaving only1.418ms or11.82µs/reduction. Two4090s have the same ideal envelope relative to one5090. These are conditional break-even budgets, not speed predictions. Equal sharding waits on the slower rank; extra nominal GPU compute does not combine freely over PCIe. Historical six-rank NCCL times are not pair estimates. Prefer0–1 for the first homogeneous TP2 comparison only when root's live leases permit, and retain a TP1 control.

AtM1 the MLP has3.5556 useful dense-equivalent FLOPs per logical weight byte; M2 can double intensity if both rows share the same weight fetch. Achieving25% or70% compute utilization cannot be inferred from peak compute or a tiny norm-fusion speedup. Continuous batching/TP are substantial only if full32K KV fit, original row scheduling, native outputs and whole-GRPO-cycle time/energy remain qualified.

## Next substantive kernel proposal

Prioritize a **native-contract mixed D256/D512 Q/K/V-normalization+RoPE operation**, preserving original native Marlin projection output, BF16 casts, learned Q/K weights, weightless V norm and exact position/cache metadata. Local D256 rotates256 dimensions; global D512 rotates only128. TP1 uses Q32/KV16 or4; TP2 uses Q16/KV8 or2. Keep `attention_k_eq_v` loading behavior and V-only LoRA differences; K and V cannot be merged after their distinct normalization/adapter branches.

This addresses a concrete missing D512/mixed-model source path, unlike rewriting prepared Marlin without an actual bandwidth profile. A standalone source fork must be default-off, register supported geometries without bailing out all local layers, and implement D512 before enabling global matching. Reuse native IR arithmetic and represented BF16 boundaries rather than copy the C-operation norm formula. First compare retained/represented low-M operands and native compiled equivalents, with independent FP32 references and separate reduction-error checks. A fused Q/K/V norm+RoPE could replace four unfused source calls with one—up to180 launches/step if the profiler confirms that execution. QKV intermediates are32,768B local and40,960B global perM1; this is chiefly a launch/reduction opportunity, not removal of the16.5GB matrix-weight traffic.

Initially leave KV writes outside the candidate. A later native cache-write fusion could remove a backend-specific scatter launch only after pinning slot mappings, cache strides/dtype and padding behavior. At32K, global attention's2.684GB useful KV reads across ten layers can dominate this small projection epilogue: inspect actual GQA KV rereads/split reductions before a new decode-attention kernel. Likewise benchmark actual small-M native Marlin/LM-head DRAM efficiency before a weight-streaming megakernel. No additional worker/controller, kernel change, allocation change or runtime dispatch is included in this report.

Actual primitive medians imply120sequential same-shape BF16 graph reductions cost1.5264ms(M1) or1.72992ms(M2), before vocab gather, scheduling and other model work. This can inform the homogeneous5090pair break-even budget; it must not be transplanted to mixedcard pairs or used as an actor prediction. Runtime evidence: `grpo31-native-TP2-peer-runtime-readout-resume-20261011-{guide-v1,latency-readout-guide-v1}.md`.
