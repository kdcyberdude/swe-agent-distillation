# E2B SFT retained roofline and remaining headroom — 2026-10-08

The hardware-limit goal remains open. The current selected run performs six changing updates in 12.010s; the compact provisional run takes 10.992s. An optimistic nominal compute reference for the useful work is 2.251s if all six cards form a pooled resource, or 2.661s with the original heterogeneous rank assignment and synchronized updates. Neither reference is a physical lower bound or a predicted attainable speedup.

| Same 274,440 input tokens / six updates | Selected | Compact provisional |
|---|---:|---:|
| Mean update | 2.002s | 1.832s |
| Input tokens/s | 22850.9 | 24967.4 |
| Useful TFLOP/s estimate | 210.661 | 230.173 |
| Nominal BF16 useful MFU | 18.740% | 20.476% |
| Six-board energy | 29575.4J | 27831.6J |

Compact throughput rises9.26%, loop time falls8.48%, and board energy falls5.90%, but its qualification remains provisional. Original strict retained dQ failures remain failed. The common-native44-task/23-repository pilot gives final NLL delta0.006656 and one-sided bootstrap upper95 delta0.011548, above the original0.01 margin. Time or energy to equivalent quality has not been established.

## Compute references

The same useful ledger totals 2,530,043,430,322,176 FLOPs. It includes required projection/head/LoRA/PLE and causal/window attention work; it excludes checkpoint replay, softmax, norms, activations, optimizer scalar work and communication. Nominal dense BF16/FP32 rates are209.5TF/s on ranks0,1,5 and165.2TF/s on ranks2,3,4, totaling1124.1TF/s. The retained simultaneous8192-square GEMM reference is1149.478TF/s, yielding 2.201s; it is an empirical shape-specific calibration, not a hardware ceiling. Retained5090 GEMMs exceed the published nominal rate because measured boost differs. [NVIDIA architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf).

| Rank | Card | Six-update useful FLOPs | F/nominal |
|---|---|---:|---:|
| 0 | RTX 5090 | 431,528,418,377,728 | 2.060s |
| 1 | RTX 5090 | 411,472,090,202,112 | 1.964s |
| 2 | RTX 4090 | 430,139,680,374,784 | 2.604s |
| 3 | RTX 4090 | 407,200,425,459,712 | 2.465s |
| 4 | RTX 4090 | 423,931,113,766,912 | 2.566s |
| 5 | RTX 5090 | 425,771,702,140,928 | 2.032s |

The maximum cumulative rank reference is 2.604s. Respecting the barrier after each changing update gives the stronger sum of per-update maxima, 2.661s. The pooled/assigned reference ratio is 1.182; this describes an ideal scheduling gap, not an observed18.23% gain available to the present workload. Whole-loop/reference ratios are 4.51 selected and 4.13 compact; they omit necessary nonmatrix work and cannot be advertised as achievable speedups. Only first-batch warmup executed matrix work was instrumented; no six-update replay arithmetic is extrapolated.

## Memory and PCIe evidence

| Selected captured board/window | Actual DRAM read+write | Average | Official reference | Own physical-counter copy |
|---|---:|---:|---:|---:|
| GPU2 RTX4090 | 1,039,877,249,024B |482.321GB/s |1008GB/s |910.526GB/s |
| GPU1 RTX5090 | 1,078,641,894,656B |507.597GB/s |1792GB/s | unavailable |

GPU2 reaches47.85% of the official reference and52.97% of its own counter-copy measurement. GPU1 reaches28.33% of official bandwidth. The windows cover99.968% and99.948% of their certain update scopes, with no internal gaps. They use different rank inputs in separate captures, so these rates cannot be summed as simultaneous six-card bandwidth or compared as a causal architecture result. No compact-candidate DRAM counter capture exists. [Official RTX4090 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/), [official RTX5090 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/).

Holding the observed traffic fixed, GPU2 would need1.032s at1008GB/s or1.142s at its measured copy rate, versus2.156s covered; GPU1 would need0.602s at1792GB/s versus2.125s. These are conditional reference times, not unavoidable traffic bounds: fusion, reduced materialization, checkpoint policy and cache reuse change bytes. Physical DRAM traffic counts reads plus writes, while logical tensor/header size is a different quantity. [CUDA bandwidth definitions](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#bandwidth).

Captured PCIe rates are0.0271/0.0235GB/s read/write on GPU2 and0.0253/0.0224GB/s on GPU1. Installed links are Gen4x16, whose encoding reference is31.508GB/s **per direction**; counter-based fixed-traffic maximum-direction times are1.85ms and1.71ms. These do not count full physical packets or establish a PCIe latency floor. There is no evidence of sustained riser saturation in these windows, and no complete unavoidable wire-byte bound. Low mean traffic can still accompany burst latency, host staging or collective waiting.

The header-only gradient export contains100 BF16 tensors with10,715,136B logical payload, or64,290,816B across six updates per rank. This is a logical current reduction-vector size, not a minimum number of PCIe bytes; no NCCL ring algorithm or transfer factor is assumed. The whole checkpoint is10.246GB and text prefix9.295GB, including a4.698GB PLE embedding table; the whole table is not read for every sparse lookup, and unused multimodal components are removed. Model setup and final exports are outside the loop. Certifying minimum DRAM or wire traffic requires actual access/communication/lifetime evidence and an explicit allowed-algorithm contract.

## Concrete remaining work

1. Complete the already-prepared pointer-QK/dP three-update exact-state screen. The selected GPU2 trace attributes84 copies totaling130.19ms to28 QK forward,28 QK checkpoint replay and28 dP calls. Component outputs are already byte-exact on both retained lengths and complete cost5.52–5.54x faster; do not repeat that passed screen. The new entry retains native dense backward. Require exact all-loss, gradient, adapter and Adam bytes before arithmetic-preserving selection; whole-training gain still needs measurement.
2. Resolve compact quality uncertainty with the prepared common-native saved-adapter holdout diagnostic, retaining the original44-task controls and strict dQ failure. Useful performance does not yet establish equivalent-quality improvement.
3. Locate one precise normalization/elementwise/cast chain before fusion. The trace has3558mul kernels totaling295.43ms, with180.06ms MulBackward0 and51.46ms PowBackward0 ancestry, but lacks source stacks and tensor shapes. Gemma4RMSNorm source uses FP32 conversion, pow-based normalization and FP32 weight multiplication before casting; this does not prove all recorded mul time is normalization. Eliminating **all** mul time gives only a descriptive1.18x isolated serial-critical trace ratio. D2D copies account26.90ms; they are not PCIe traffic. Preserve represented inputs/incoming gradients and precision boundaries in any candidate screen.
4. Review attention checkpoint replay and heterogeneous rank work together. Existing MLP cache already saves42.84–68.20GB logical outputs across six updates and avoids104.44–145.55TF/rank replay. Peak reserved memory reaches23.50GB on24GiB cards and27.70GB on32GiB cards. Saving every remaining activation is not free. Rank phase timings include collectives: compact reduces backward by about0.97–1.02s on every rank although only SM89 ranks are patched, so collective waiting prevents causal attribution from those totals alone. Use aligned critical-path evidence when it resolves a specific assignment/cache choice.
5. Keep fused FA2SM89/FA4SM120 training as a separate arithmetic milestone after cheaper changes. The pinned FA4SM120 default head256 backward tile exceeds99KiB shared memory; it is not ready here. Local fused statistics also differ from native BF16 QK/probability boundaries. Reuse the added-links source/toolchain report, and later require exact causalwindow(511,0), scaling1.0, GQA8:1, same QKV/gY FP64/row/GQA and training-quality checks.
6. Keep offload and PCIe decisions specific to the workload. Current E2B uses resident replicated parameters and GPU activation storage; introducing offload to increase riser occupancy would add traffic.31B QAT offload and both complete GRPO cycles remain separate later stages. Optimize a collective/topology seam only when it appears on the measured critical path.

A physical-limit certificate is unavailable: there is no complete necessary arithmetic/traffic/dependency ledger, no proven hardware upper-rate envelope for actual instructions and clocks, and known avoidable materialization, scalar/cast operations and replay remain. Compute, DRAM and PCIe costs overlap; independent ceiling times cannot simply be added. The goal must remain open.

All source/result hashes, per-rank arithmetic/phase/memory ledgers, bounded header receipts and conditional-rate calculations are retained in the companion JSON. This audit imports no framework, reads no tensor payload and invokes no GPU or new profiling.
