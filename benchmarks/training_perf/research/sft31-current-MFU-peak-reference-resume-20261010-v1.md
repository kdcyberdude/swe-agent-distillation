# Fixed nominal BF16 MFU capacity confirmed

The six-card dense BF16 Tensor Core / FP32 accumulation capacity is **1124.1 TFLOP/s**: 3 × 209.5 (RTX5090) + 3 × 165.2 (RTX4090). This confirms the fixed denominator for the stated three-plus-three allocation. GPU6 stays excluded; actual allocation/lease identity remains root's runtime check.

| Peak Tensor format | RTX5090 dense / sparse effective TFLOP/s | RTX4090 dense / sparse effective TFLOP/s |
|---|---:|---:|
| BF16, FP32 accumulation | 209.5 / 419 | 165.2 / 330.4 |
| FP16, FP16 accumulation | 419 / 838 | 330.3 / 660.6 |
| TF32 | 104.8 / 209.5 | 82.6 / 165.2 |

RTX4090 values and accumulation labels were visually verified in NVIDIA Ada V2.02, Appendix A/Table2, printed page30 (zero-based29); footnotes are on page31. [Official Ada PDF](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=30).

RTX5090 and comparison RTX4090 values were visually verified in NVIDIA RTX Blackwell V1.1, Appendix A/Table3, printed page47 (zero-based46); column header is page46 and footnotes page48. The web opener failed; a bounded direct HTTPS200 download of the same official URL succeeded. [Official Blackwell PDF](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47).

Both documents specify nominal peaks at GPU Boost Clock and mark the second number as effective sparsity throughput. The dense BF16/FP32-accumulation denominator therefore uses the first BF16 number. FP16 accumulation and TF32 are different rows and cannot be substituted for this fixed BF16 baseline. TF32's rounded table values do not exactly reproduce half the BF16 total.

The aggregate sparse BF16 figure is 2248.2 TFLOP/s and is ineligible for dense SFT accounting. Observed clocks, kernel math, occupancy or a slow FP32 attention path do not change the fixed nominal capacity. Useful MFU remains summed useful learner FLOPs divided by 1.1241e15 FLOP/s and full productive elapsed time, with warmup/replay excluded and stalls/communication included. At25%, useful throughput is281.025 TFLOP/s; a600-second interval requires at least1.68615e17 useful FLOPs.

Direct downloads totaled12,139,929 bytes, below16MiB, onCPU45/CVDempty/math1/AS512MiB. Temporary PDFs/renders stayed outsideGit; only this compact note and JSON evidence are retained. No GPU, experiment, queue or existing source was changed. This verifies nominal capacity and does not qualify actual MFU or hardware bandwidth/power.
