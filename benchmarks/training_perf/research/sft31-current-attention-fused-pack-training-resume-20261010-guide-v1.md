The candidate is default off and imports only the standard library on load. It
combines the frozen generic centered learner core, earned reusable packing,
Triton 3.7.1 fused dS packing, and the owned empty-fill scope. Existing source
files remain unchanged. This packet is source-ready; it confers no CUDA,
numerical, training-quality, speed, sustained-MFU or hardware-limit approval.

`create(torch, enabled=True)` returns `forward(q,k,v,window)`,
`vjp(q,k,v,go,window)`, `validate(q,k,v,go=None,window=None)`, `flags`, and the
**unchanged** original `ledger`. Extra accounting is separate:
`packing_ledger`, `fused_ledger`, `fill_ledger`. The API takes the actual supplied
framework only after root admission. Kernel binding lazily imports the frozen
training-interpreter Triton 3.7.1; import alone does not compile a CUDA kernel.

The supported contract is B1/Q32/T1225–1952, represented BF16 CUDA inputs and
incoming gradients on one device. Local attention is KV16/D256/window1024/G2;
global attention is KV4/D512/causal-only/G8. Query chunks remain 1024 with the
original local key starts. Q/K/V layouts retain the original core's slicing and
reshape behavior. The fused kernel accepts the actual positive P/dP/delta
strides, rather than substituting contiguous input strides. These scratch
operands come from the unchanged FP32 probability, mm and delta computations.

Thirteen individually checked seams invert the complete rendered source back
to generic core SHA e4d17b7ad1c99ada847261a1f9090305df59e3ff4e3eae123571d0f998039431.
Seven seams reuse grouped high/residual planes; six fuse dS packing and expose
its separate ledger. The FP32 P, dP, delta and reduction remain unchanged. The
frozen kernel uses separate `sub.rn.f32`, `mul.rn.f32`, BF16 RTNE, then separate
FP32 residual subtraction. Only absolute query zero is analytically zeroed;
near-zero gradients retain the original policy. Head additions remain ascending
within a KV group, with reverse outer query chunks and reverse group traversal.

There are four physical group pack planes: P high/low and dS high/low. dS is
packed once, then its reshape views feed dQ and its per-head transpose views
feed dK. P is packed once and its per-head transpose views feed dV. Outputs have
no input alias and every logical element is written. Planes are allocated per
group, held through the consumers, then deleted by the original group suffix;
there is no mutable cross-group pool or early overwrite. The implementation
relies on PyTorch mm and Triton using the caller's current CUDA stream. Actual
device consumer ordering and allocator behavior still require the bounded
operation screen; the CPU descriptor proof does not establish a CUDA join.

Per full forward+VJP with T>1024, local counts are 96 forward /384 backward mm,
32 fused launches, 32 forward packs and 64 backward packs. Global counts are
24/288 mm, 8 fused launches, 8 forward packs and 16 backward packs. Original
`ledger` keys and values have no packing or fill fields. Let
`S=1024²+(T−1024)*(T−1)` locally and
`S=1024²+(T−1024)*T` globally. Forward pack and fused elements are `32*S` each;
backward pack elements are `64*S`. For one learner warmup plus genuine Adam1,
the retained current model contract remains forward mm20160/backward44160,
64320 total BF16 mm, zero-row3840/GQA-add8640/outer-add6720, 360 manual regions.

Empty-fill suppression encloses only each private forward or VJP. Entry must
already have deterministic=True, warn_only=False, TF32=False, and both reduced
precision matmul flags=False. It restores the incoming fill value in `finally`
and records secondary restoration errors without replacing an ordinary primary
exception. All explicit `zeros_like` accumulators remain unchanged. The fill
property is process-wide: the admitted runner must exclude simultaneous unrelated
framework allocations while this private scope is active. Pre-CUDA cuBLAS
workspace and original strict region ownership are responsibilities of that
runner, not silently supplied by this core.

At T1952, four group BF16 planes total at most 115,933,184B global or
28,968,448B local. This is a logical coexistence bound, not measured incremental
allocator use. Removing FP32 dS does not justify a smaller board cap without a
real measurement. Saved learner QKV, existing FP32 gradients, product results,
layout copies, Triton specialization caches and outer-checkpoint lifetimes
remain in the existing learner's budget. The first GPU screen must retain the
existing operation caps and fail honestly on API, compilation or fit problems.

The focused proof executes 72 new bound descriptor cases (all 36 retained rank
and batch lengths, both geometries), actual view-consumer counts, fill restoration
for both incoming values, actual VJP failure restoration, irregular kernel
strides and tiny scalar tail masks. It lifts only three old descriptor
definitions and does not replay the old suites. Run it once on its named CPU:

```
timeout 120s taskset -c 44 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-fused-pack-training-resume-20261010-proof-v1.py
```

The receipt is append-only. Its stand-ins prove new source binding, shape,
write-before-consume and accounting contracts; actual generated kernel parity,
variable-T device behavior, autocast interactions, numerical error distributions,
learner finite states and pilot quality remain held. Reuse represented fixtures
and references only after their original math/input/incoming-gradient joins.
