# Communication accounting for the current large SFT route

The retained profile measures 1.085 seconds of source-correlated NCCL residence for raw layer gathers. It does not measure PCIe bytes or prove link saturation. Keep DRAM and wire bandwidth unknown on the dashboard.

The current layout holds 16,473,784,320 bytes of original packed weights across six ranks, with 2,745,630,720 bytes per local shard. A standard six-rank ring transfers five sixths of each exact layer bucket in each direction per rank. The full model storage size is not an individual collective payload. Reused frontier layers, channel distribution, protocol traffic, arrival waits and overlap need actual per-work joins.

NCCL can dispatch a runtime function through its device function table even when the CUDA kernel carries a different specialized name. The profile symbol `AllGather_RING_LL` alone therefore cannot establish LL as the executed protocol. See [the device dispatch](https://raw.githubusercontent.com/NVIDIA/nccl/v2.29.7-1/src/device/common.h).

The [LL primitive](https://raw.githubusercontent.com/NVIDIA/nccl/v2.29.7-1/src/device/prims_ll.h) stores eight data bytes and eight flag bytes in a sixteen-byte line. Apply that buffer-format overhead only after establishing the actual per-work protocol and transport; it is not a measured PCIe traffic counter. The [ring gather implementation](https://raw.githubusercontent.com/NVIDIA/nccl/v2.29.7-1/src/device/all_gather.h) establishes the algorithmic steps. Neither source proves the current learner's wire utilization.

The [P2P transport source](https://raw.githubusercontent.com/NVIDIA/nccl/v2.29.7-1/src/transport/p2p.cc) maps peer device buffers for P2P/CUMEM. The existing runtime connection receipts are separate evidence for the learner. CPU setup and proxy control do not by themselves imply tensor staging through CPU memory.

These are primary sources for NCCL v2.29.7-1, with bounded source hashes retained in the adjacent JSON. They are reference source, not a binary-to-source execution proof. This investigation used no framework import, GPU operation, tensor payload or raw trace reread. It establishes no training speedup or hardware ceiling.
