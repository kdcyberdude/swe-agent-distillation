# Small E2B32768 operation preparation

CPU source preparation passed; no GPU, framework import, queue, lease or admission action. Owned new files only. Arithmetic and training qualification remain held.

`attention-candidate-v1.py` reuses the SHA-pinned original generic centered-BF16 fused-pack training provider and all four transitive sources. It does not import the actively running large32K candidate. Nine exact core seams and four pointwise geometry seams change only length/head/window/tile geometry and diagnostics. Whole-source inverse returns the original rendered provider core and original pointwise function; the provider's own inverse checks its packing/fusion arithmetic. CPU proof compiles all sources, validates the two E2B geometries with framework-free stubs, checks all query blocks/boundaries and causal/window edge semantics, and checks default-off behavior.

Exact geometry: B1,T32768,Q8,KV1,groups8. Local D256/window512/querychunk1024; global D512/causal/querychunk256. Text model native scaling is1.0 in the installed `Gemma4TextAttention` constructor; the operation consumes already-normalized/RoPE-transformed represented BF16 Q/K/V, and does not multiply by1/sqrt(D). It returns token-major output and head-major Q/K/V gradients. The native layer's KV-sharing machinery must remain outside any future operation binding; this probe changes no layer state or sharing. There is no model binding yet.

The earned provider's ascending per-head h=0..7 KV sum order, reverse query-block accumulation order, masks, analytic one-key dS zero and fused separate-rounding pack kernel remain untouched. This does not prove equality with stock native eager's backend reduction order. The core intentionally uses FP32 score/softmax and dual BF16 products; it is an arithmetic candidate, not stock eager replay. Its VJP approximates ideal attention using candidate FP32 P rather than exactly differentiating the rounded forward. Numerical qualification must compare both native and candidate against independent FP32 grouped/reduction references on identical represented inputs and incoming gradients, declare tolerances before assessment and report reference spread/outliers. No FP64 GPU arithmetic is introduced.

Maximum one FP32 probability/logit tile: local50,298,880 bytes, global268,435,456 bytes. Every block covers only a query chunk and allowed key extent, never32768x32768 scores. Multiple simultaneous tiles, output/gradient accumulators, temporary GEMMs and allocator overhead still require an actual fit screen. No cache, CPU activation transfer, attention probabilities retained across layers, or CUDA graph is used.

## Root-admitted probe

`attention-fit-v1.py` without arguments exits default-off with zero GPU calls. Root may run one scope on one explicitly leased UUID after source review, with the existing benchmarks interpreter and external hard timeout:

```
timeout --signal=TERM --kill-after=5s 180s taskset -c 43 benchmarks/.venv/bin/python benchmarks/training_perf/research/e2b-sft-32k-context-resume-20261011-attention-fit-v1.py --run --scope local --gpu-uuid GPU-ROOT-ASSIGNED
```

Root must export exactly that UUID in CUDA_VISIBLE_DEVICES and CUBLAS_WORKSPACE_CONFIG=:4096:8 before process startup. GPU6 is excluded. No UUID or lease is acquired by the script. Use `--scope global` for the independent global fit. Each scope is <=180s,8GiB PyTorch allocator cap,4GiB hostRSS watchdog and one math thread; allocator cap excludes CUDA context/driver memory. Retain stdout/stderr and exit status through the root runner. No automatic retry or other GPU fallback.

Actual synthetic tensors use token-major projection allocation transposed to head-major QKV; strides are checked, not replaced by convenient contiguous head-major layouts. Source seed32768 and BF16 amplitude1/32 are fit inputs only, not retained-model numerical evidence. Forward and VJP synchronize separately; finite checks split output on token axis1 and gradients on token axis2. Expected count checks include local96FW/1152BW matrix calls, global384FW/4608BW, one pack forward/two packs backward per block, one fused dS launch per block,8 analytic one-key rows, and restored deterministic empty-fill scopes. Output reports timings, peak allocated/reserved bytes, RSS, strides and all ledgers. No throughput, training-quality or numerical promotion follows from fit/finite success alone.

The candidate currently accepts exact32768 only. The separately frozen natural long cohort32078..32212 requires its own explicit geometry admission; no silent variable-length widening is included here.
