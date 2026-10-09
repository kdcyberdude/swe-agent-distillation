# Small SFT: useful compute and memory opportunity in local attention

The current objective is useful MFU, GPU memory bandwidth efficiency and exposed PCIe communication cost, with faster training as the consequence. The current qualified best remains the comparison baseline. The historical filename does not imply a forced 10× target or a measured speed prediction.

Current small SFT takes 87.159 seconds for the prescribed 48 updates, including a 71.647-second loop. Useful MFU is 25.13% against the nominal dense BF16 reference. Time to equivalent quality and a hardware-limit certificate remain unknown.

The important remaining local-attention opportunity is on SM120. GPUs0,1,5 still execute dense `[8,T,T]` local attention; their original AV outputs are already saved for checkpoint replay. GPUs2,3,4 already have packed local QK/dP/pointer AV and compact dQ/dK/dV. Repeating those SM89 changes would double-count prior optimization. Current rank1 has reliable attention attribution, but its observed 137–140 ms lead over the next local gradient producer is neither an exposed whole-update cost nor a predicted gain.

The local contract is eight query heads sharing one K/V head, BF16 represented inputs, dimension256, scale1.0, dropout0, no softcap and the original additive BF16 mask. Each query permits its own key and the preceding511 keys. For `T >= 512`, the allowed pair count is `512*T - 130816`. Skipping every other pair preserves the intended window and objective, subject to finite-input and exact-zero masked-weight witnesses. It does not authorize truncating input tokens, removing allowed keys or changing the loss.

| One local layer, eight heads, dimension256 | T7437 | T8192 |
| --- | ---: | ---: |
| Dense / allowed pair ratio | 15.04 | 16.52 |
| Dense six-product forward/VJP arithmetic | 1.359TF | 1.649TF |
| Allowed six-product arithmetic | 0.090TF | 0.100TF |
| One dense FP32 probability tensor | 1.648GiB | 2.000GiB |
| Existing 64-row/577-key packed FP32 tensor | 0.129GiB | 0.141GiB |

These are operation and logical-storage counts, not runtime, peak allocator memory or physical DRAM counters. The six products are QK, AV, dP, dQ, dK and dV; layer0 has five required products because its frozen K path has no trainable input. Checkpoint replay, softmax, layout, padding, GQA reductions and scratch are additional costs. AV replay avoidance is already selected on SM120.

The useful-FLOP ledger already uses the allowed causal/window pairs. Removing dense masked work therefore reduces executed instructions and materialized bytes without subtracting useful FLOPs again. More useful MFU at lower physical traffic would be a successful outcome. Driving bandwidth occupancy up by adding unnecessary copies would not be progress. The BF16 nominal reference is a bookkeeping proxy; an FP8 or FP4 implementation needs a reference for its actual supported instructions and precision mix, while retaining the same useful-work numerator for comparisons.

The held next route is a single BF16-input local forward/backward operation on SM120, after the current precision-localization decision. First establish a complete32×32 backward tile storage and warp-layout ledger, then compile only a private frozen candidate. The four main BF16 operand buffers account for65536 bytes; this is not a complete shared-memory proof. The unmodified64×64 choice already needs131072 operand bytes, above the101376-byte SM120 limit. Upstream storage also includes P/dS and statistics, so a capacity predicate that checks only operands is insufficient. [Pinned SM120 capacity code](https://github.com/Dao-AILab/flash-attention/blob/94e22c906678e5483fa0e9e24d8e787bc2c0ed4c/flash_attn/cute/flash_bwd_sm120.py), [pinned complete storage definition](https://github.com/Dao-AILab/flash-attention/blob/94e22c906678e5483fa0e9e24d8e787bc2c0ed4c/flash_attn/cute/flash_bwd.py).

Use only the retained `local513` and `local1025` represented inputs, masks, incoming gradients and existing higher-precision outputs for the first screen. Require full Y/dQ/shared-dK/shared-dV checks with the unchanged coordinate, every-row and exact-zero gates. Include all layout, GQA, validation, scratch and backward cost. No new FP64 reference GEMMs or training are needed for that decision. Native strict failures remain failures. An upstream fused kernel changes native score/probability rounding and shared-head accumulation; the precision decision must specify that contract before the candidate is frozen. Longer actual-input operation measurements and a matched training pilot follow only if the cheap screen succeeds.

Previous generated windowed F64 controls already passed the retained four-case accuracy screen; rerunning them adds no evidence. They prove neither a BF16/FP8 candidate nor current7–8k actual-model quality. Previous packed-QK SM120 arithmetic differences, compact dQ failures, inconclusive old44-task quality, and the slower FP8 pair stay visible. FA2 separately declares BF16/no-dropout head256 training support on Ada, but that is not an improvement claim against the current SM89 compact path. [Pinned official support](https://github.com/Dao-AILab/flash-attention/blob/94e22c906678e5483fa0e9e24d8e787bc2c0ed4c/README.md).

No current PCIe wire saturation or bandwidth floor follows from the attention profile. Local attention changes resident GPU work; it does not inherently change the trainable gradient payload. If faster local producers expose collective waiting, join actual bucket bytes/readiness and aligned rank intervals before changing P2P routing or riser allocation. Original48 updates, workload, objective, six-GPU allocation and quality requirements remain fixed. The companion JSON records sources, conditional arithmetic and the held bounded experiment.
