# Minimal reusable packing and row-fusion design

Default off. This is a source design and scalar/geometry proof, not an executable GPU candidate or a dispatch-ready worker. It preserves the frozen earned local/global cores. The first centered learner job has completed; root closure and its profile determine whether this region deserves the next GPU screen.

The exact seams are local candidate f72d4a29 and global candidate 66c6a508: dual lines44–50, probability55–60, and VJP90–114. Current probability materializes masked FP32 logits and FP32 softmax. Backward computes delta=sum(P*dP), dS=P*(dP−delta), and explicitly clears only the absolute query0 dS row. There is no anchored V−Vp/K−Kp operation in this core. Native tensor-core products return FP32 from BF16 operands; GQA sums remain ascending FP32 and outer chunks remain reversed.

## Smallest seam before a new row algorithm

Split dual into pack(A) and product(high,low,B). Pack is high=BF16(A), low=BF16(A−FP32(high)). Product remains the existing FP32-output high×B plus low×B, in that order.

Pack grouped dS once before dQ. Reuse its slices/transposes for every dK head; pack grouped P once before the per-head dV loop. Keep the existing PyTorch probability, delta and dS operations for this first ablation. This avoids repeating the dS decomposition; grouping P reduces pack invocation granularity but does not remove its total element count. The change requires an exact pointwise-layout/stride check: packing after a transpose and transposing an already packed plane have equal scalar values, but actual matmul algorithm/layout selection must be measured and screened.

| One full retained operation | Local G2/D256 | Global G8/D512 |
|---|---:|---:|
| Tensor-core mm calls, unchanged | 96 FW + 384 BW | 24 FW + 288 BW |
| Original backward pack invocations | 160 | 136 |
| Group-reused backward pack invocations | 64 | 16 |
| Duplicate dS FP32 elements no longer packed | 88,936,832 | 88,965,632 |
| BF16 high/low output bytes removed across the operation | 355,747,328 | 355,862,528 |
| Conservative four retained BF16 planes, largest group | 27,691,200 B | 110,822,400 B |

These are source element/write counts, not measured DRAM savings or certified allocator peaks. Separate products, FP32 output additions and the original ordered KV reductions remain. There is no bmm, new replica, FP64 contraction or extra useful-FLOP credit.

## Meaningful row-fusion successor

A softmax-pack kernel takes the existing FP32 QK output plus absolute start/end/kstart and the original causal/window contract. For each head/query row it applies the exact mask, reduces over every valid key, computes FP32 P, and writes P, P_high and P_low. Local outer chunks are (0,1024,0) and (1024,1924,1); global uses kstart0 for both. The second local row plane has 1,923 keys, not 1,924. A padded row domain of 2,048 would need explicit out-of-domain masking; it is not feature padding.

A delta/dS-pack kernel takes the SAME FP32 P and FP32 dP, computes the full-row FP32 delta, writes retained FP32 delta and dS, then writes dS_high/dS_low. dQ and each ordered dK contribution use views of those same packed dS buffers. dV uses the packed P. Absolute query0 alone receives the established one-valid-key zero; no threshold or nearzero repair is introduced.

If launched once per original GQA group/query chunk, this would add 32 FW + 64 BW row-kernel calls locally, or 8 FW + 16 BW globally, around the unchanged mm calls. These are declared call counts, not successful device ledgers. Work inside each launch still spans every required row/key. Keep the full-row fan-in; a key tile cannot publish completed P or delta early.

Fusing softmax or delta changes reduction/exp rounding and is a new numerical cohort. FP32 storage alone does not preserve the PyTorch result. Prevent reassociation of P*(dP−delta), specify BF16 nearest-even conversion and retain the FP32 residual subtraction order. A compiler/API/device implementation and its actual deterministic/precision behavior are missing. No source proof can certify cancellation accuracy, especially the earned nearzero row tails.

## Lifetimes, resources and admission dependencies

All packed planes are private to the current operation's GQA group/query chunk. Retain dS_high/low through dQ and the last ordered dK consumer, and P_high/low through the last dV consumer; then release them. Keep current FP32 P/dP/dS until their consumers complete. Do not retain planes across layers or add graph/CPU tensor retention. The conservative extra-plane allowance excludes packing workspaces, returned gradients, scaffold/reference/metric allocations and allocator reservations. Actual fit is unknown despite the existing operation's measured fit.

The unchanged manual strict scope remains Det=true, warn=false, TF32=false and BF16/FP16 reduced-precision reductions=false, with prelaunch CUBLAS_WORKSPACE_CONFIG=:4096:8 and original flag restoration/primary-secondary cleanup. New source must bind to the actual manual runner, not the old SDPA nested-grad Scope. Keep fixture/reference/source/view joins and actual mm plus row-call ledgers. No synchronization or P2P protocol change belongs in this compute ablation; current owner/FSDP/device/used-stream release joins and failed-join retention remain required.

First source implementation should target local T1924/D256/G2/window1024 only. Root may admit at most two full operations/card on GPU0/3, second profiled, with 60 s worker/75 s whole job, CPU1/math1, host4GiB, allocator3GiB, incremental board4GiB, artifact64MiB/file16MiB. Reuse exact BF16 Q/K/V/gO, strides, mask, scale1 and the unchanged pinned reference/predeclared numerical policy, including error distributions, row coordinates/norms/residuals, outliers and exact-zero gates. No tolerance edits, new reference or FP64 operation.

A held source implementation, then operation gates, then a genuine full-update pilot are separate dependencies. D512/global and variable-T production geometry need their own proof before a learner binder. Only a later continuous genuine learner interval can establish the 25%/600s target. Packing, recompute and row kernels never enter the useful numerator. No new GPU operation or quality/speed/sustained qualification follows from this packet.
