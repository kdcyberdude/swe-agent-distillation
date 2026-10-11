# Native31B small-M norm-chain fusion

Status: concrete CUDA implementation and CPU proof complete; compilation, actual native comparison and GPU timing are the next root-admitted operation. No GPU/framework/model/tensor/trace/DSO payload was read or run in this preparation. Only new `grpo31-vllm-megakernel-resume-20261011-fusion-*` files were written. The source/default-off/BF16-boundary proof passed using244,345 bytes of pinned source under CPU43/1GiB/180s.

## What is measured, and what is not

Retained evidence establishes native original-weight M1 operands and successful two-row M2 chronological requests, not kernel-level critical-path attribution. Existing source report: one M1 HTTP wall8.5114s/224 tokens includes3.48927s of separate durable stages; do not subtract nested timers to infer GPU share. M2 host pair15.290896632s includes instrumentation; no matched serial control or long32K M2 fit exists. Source confirms prepared resident Marlin W4 weights/scales/workspace. There is no evidence that reloading/repacking those weights is the serving hot path.

Native retained M1 was BASE with no active adapters; original learner LoRA targets q/v. Thus a gate/up LoRA fusion would target the wrong adapter layout. The150528B retained M1 tensor payload contains gate/up input/output, activation-down input and down output. It does **not** contain this post-attention branch, residual or two norm weights. Its finite/source proof is reusable provenance evidence only; rereading or pretending to replay it would not qualify this candidate. No additional payload read was performed.

The selected bounded fusion is `Gemma4DecoderLayer.forward`:

```
post_attention_layernorm(branch)
BF16 residual add
pre_feedforward_layernorm(sum)
```

Return both normalized MLP input and rounded residual sum. Preserve the following native merged W4 gate/up, GELU-and-multiply, W4 down, Q/V LoRA Punica routing, RoPE, attention and32K KV allocation untouched. This candidate works for BASE and q/v LoRA. It is a provisional launch-overhead target, not a measured highest-cost operation. In TP2, it must consume a completed O-projection all-reduce result; a rank partial is invalid. No TP/memory allocation change is included.

## Exact source route and existing fusion

Installed source pins are retained in `fusion-proof-v1.json`:

- `vllm/model_executor/models/gemma4.py`: actual norm chain and merged MLP; standard RMSNorm weights, not GemmaRMSNorm's1+w convention.
- `vllm/model_executor/layers/layernorm.py` → `vllm/kernels/vllm_c.py` → `_C.rms_norm` for the C implementation. Batch-invariant/IR dispatch can select another implementation; actual actor binding remains to be observed.
- `vllm/model_executor/kernels/linear/mixed_precision/marlin.py`: consumes already-prepared native W4 arrays/workspace.
- `vllm/lora/layers/base_linear.py` and Punica GPU wrapper: base native linear plus FP32 shrink temporary then expand/add. Q/V adapters do not justify modifying MLP gate/up.
- `vllm/compilation/passes/fusion/add_rms_fusion.py`: an existing AddRMSNormPattern can already fuse residual-add+second norm. It does not fuse both norms in this source pattern, but actual compiled graph coverage is unknown.

CPU45 scheduler-profile preparation measures native dispatch/graph-mode forward intervals, not per-chain launches. No actual trace currently proves three unfused launches. The probe compares three explicit native calls and labels that control accordingly; any resulting speedup is not an actor gain. Before production binding obtain the actual actor's compiled fusion/IR choice and compare against its real chain (possibly already two kernels).

## CUDA candidate and arithmetic contract

`fusion-norms-v1.cu` implements only H5376, M1 or M2, contiguous aligned BF16 tensors. One CTA per row,672 threads, each thread8 contiguous elements. Both FP32 variance reductions use CUB BlockReduce<float,1024> with672 valid items. This follows the available local vLLM source, whose git commit differs from installed0.30.0 gced6857af. Source-tree equivalence with the loaded native DSO is therefore **not** established.

The first norm output is explicitly rounded to BF16 before addition; the residual sum is explicitly rounded to BF16 before its variance and returned residual. The CPU proof retains witnesses showing either omitted rounding changes the contract. Multiply order is x*inv_rms*w, with native-style float accumulation and rsqrtf. No FP64 GPU arithmetic, model quantization change, LoRA scaling change or KV state access occurs.

Because local source and installed DSO provenance differ, treat this as an arithmetic candidate until the operation screen. Exact native bytes are a diagnostic, not an automatic pass/fail. Predeclared independent FP32 full-reduction and grouped-reduction references retain both BF16 boundaries. Per-output criteria: abs error <=0.0078125+0.015625*abs(reference), relative RMS error<=0.004, and independent-reference spread<=0.25 of that allowance. The absolute floor covers cancellation near zero, relative allowance corresponds to a small number of BF16 rounding steps, and tighter RMS prevents widespread drift. Native must satisfy the same criteria. Results for normalized output and residual output are reported separately, including maximum error and allowance ratios. This short synthetic screen does not qualify actual model states or training quality.

## Hardware/memory bound

For native MLP gate/up+down at M1, useful dense-equivalent work is693,633,024 FLOPs and logical W4+BF16-scale weight bytes195,084,288: **3.5556 useful FLOPs per logical weight byte**. If the full pair streams once from DRAM, useful compute is bounded by3.5556 times achieved DRAM bytes/second; M2 can double this ratio only if weights are shared once across both rows. Cache reuse, actual transactions, other model layers, head/LoRA and KV reads change the measured bound. No measured HBM bandwidth or70%/25% compute-utilization feasibility claim exists.

This fusion's explicit unfused-chain traffic model is118,272B/M1 versus64,512B/M1 fused, saving53,760 logical bytes or3.23MB over60 layers. The60 native MLP pairs alone represent11.705GB logical weight bytes, so this small traffic saving cannot transform a weight-bandwidth-bound decoder. Its plausible benefit is up to two eliminated launches per layer if all three calls are actually separate, or one if add+norm already fuses. Express the opportunity as120 or60 times measured launch/chain overhead; do not assume a launch latency. One or two norm CTAs also cannot saturate all SMs. Separate SM89 and SM120 runtime measurements are necessary.

## Root operation dispatch

Files: `fusion-candidate-v1.py` (default-off compiler/ctypes binding), `fusion-norms-v1.cu`, `fusion-probe-v1.py`, `fusion-proof-v1.py/json`. No old native/source files are patched. Operation binding accepts disjoint resident input/output arrays and returns both outputs without allocation. Compilation uses nvcc-O3, native-style fmad, the actually admitted SM89 or SM120 architecture, no torch C++ headers and no weight payload.

Default invocation of the probe emits zeroGPU/compiledfalse. Root may admit one physicalGPU4/5 after the small-attention fit, with exact UUID env, no competing GPU operation, CPU43/math1,1GiB parentRSS watchdog,4GiB torch allocator cap and180s hard outer timeout. Compiler subprocess has its own90s timeout; root should bound aggregate process-tree RAM at1GiB (the parentRSS watchdog alone does not include compiler RSS). GPU allocator cap excludes driver/context allocations. Retain fresh binary, stdout/stderr/exit status; there is no fallback or retry.

```
timeout --signal=TERM --kill-after=5s 180s taskset -c 43 benchmarks/.venv/bin/python benchmarks/training_perf/research/grpo31-vllm-megakernel-resume-20261011-fusion-probe-v1.py --run --gpu-uuid GPU-ROOT-ASSIGNED --build-output /ABSOLUTE/ROOT-OWNED-FRESH.so
```

The probe checks M1/M2 and three represented-input scales, separately reports native/reference/candidate errors, and times warmed AB/BA200-call CUDA-event samples only at the representative scale. GraphOFF; no model load, actual retained norm fixture or actor integration. Root must obtain actual norm operands plus source-bound compiled actor coverage before actor promotion. The unchanged native W4 checkpoint, prepared Marlin kernel and32K KV path remain the baseline.
