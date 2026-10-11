# Three-plane arithmetic hypothesis

`three-plane-v1.py:create(torch, enabled=True)` privately renders the pinned
unoptimized centered core with only original E2B32768 geometry and the
three-plane product seams. It uses no fused pack kernel and edits no frozen
file. `create_variable` is the separately selected T2..32768 geometry for eventual
GRPO; its inverse is checked independently. Both entries remain default off.

Each FP32 P/dS operand decomposes into BF16 `high = bf16(a)`,
`low = bf16(a-high)` and `third = bf16((a-high)-low)`. Three BF16-input,
FP32-output matmuls combine left-associatively. The dS planes are packed once
for gQ and reused as transposed head views for gK. P planes are packed once per
backward tile for gV. QK and dP products, native causal/sliding masks, exact
analytic query0 dS zeros, FP32 shared-KV head/tile fan-in and final BF16 gradient
returns stay as in the frozen centered base. Forward probabilities recompute in
backward; no across-layer P/dS storage is introduced.

The pure-Python proof uses identical represented FP32 operands and BF16 right
operands. Across 10,005 finite scalar samples with exponents -20..20, three
planes reconstruct each represented input exactly; the worst dual residual is
4.0 for the largest-magnitude operands. Across 256 sign-opposed ideal dot
examples, the largest dual quantization-only absolute error is
3.5366974771022797e-6 and the three-plane error is zero. These are decomposition
checks with mathematical dot sums, not CUDA accumulator, full attention,
gradient, training quality or throughput results. Actual FP32 matmul summation
and near-cancellation can still dominate error; no tolerance is relaxed.

Source/strict-fake checks cover localD256/window512 and globalD512 geometry at
T2,255,256,257,512,513,1024,1025,32768, all block coverage, zero query0 planes,
unchanged QK/dP and FP32 fan-in, both source inverses and default-off rejection.
The independent compensated retained-input oracle must decide whether this
hypothesis warrants an actual GPU screen on the same retained inputs.

Affected P/dS products perform three matmuls instead of two. Their ideal
compute-bound throughput ratio versus dual is at most 2/3; actual overall
throughput is unknown because QK/dP and other work are unchanged, and extra
packing/storage may matter. Useful MFU must count only original attention work,
excluding duplicated/triplicated representation products. No performance or
training candidate is promoted by this preparation.
