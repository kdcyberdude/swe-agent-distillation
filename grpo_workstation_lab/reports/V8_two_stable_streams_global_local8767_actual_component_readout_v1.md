# Actual two-stream global/local8767 components

Both one-GPU RTX5090 components passed exact forward,dQ,dK,dV bytes for candidate and repeated baseline, completed naturally, and ended their exact original leases. ROOT verified the saved full BF16 tensor shapes and raw output hashes. This analysis reads saved JSON only.

| Component | Baseline BW mean | Candidate BW | BW elapsed reduction | FW+BW elapsed reduction |
|---|---:|---:|---:|---:|
| global8767 | 9.792038s | 5.024189s | 48.69% | 48.00% |
| local8767 | 2.226930s | 1.175750s | 47.20% | 45.78% |

Each original8767 backward made72 calls with at most2 pending, two distinct stable handles, and serial original-order CPU drains. Each worker scope records warm33 plus8767:80 submitted/80 drained, both streams fenced, state cleared. GPU allocator peaks remain within the original4GiB and saved live-owner memory within8GiB.

These component measurements are below50% less elapsed. They establish exact component bytes and useful wall-time improvement. No candidate concurrency trace, achieved occupancy,4090 correctness, full32k capacity or complete training speed result is claimed. The matched six-rank full144 gate must verify all unclipped gradients before Step, then original update/export/fresh-owner resume.

Detailed source/owner/terminal/lease pins and timing scope: `V8_two_stable_streams_global_local8767_actual_component_readout_v1.json` (SHA256 `50e63423327144e13c0a4e980c4f803193b818c1eea20cce3deb9ffaf98aac59`).
