# Grouped attention v3 independent CPU review

Decision: **approved for CPU component scope**, with no concrete source defect found. No CUDA execution approval marker is issued.

## Exact sources

- Attention v3: `a2e71261415315aaf295474959705c3db49610c70a41f127b1f7b9fe4fd282d8`.
- BF16 policy wrapper v3: `d0b747d68e25fa6855c90086230b55d4282d70522e935a6985b6758cc1f85b98`.
- Complete seven-file reviewed source map and unchanged prior versions are in the [JSON report](grouped_attention_v3_independent_CPU_review_v1.json), SHA `9f70281bd28d6c55fbc0805e85a1aeec8f38da11a19151f597cf00f3bb87a352`. Live files and reviewer archives match. Framework dependency hashes are recorded; this component review does not approve a complete runtime package.

## Independent evidence

Both author CPU test methods passed independently (2.57s). Additional actual cloned full forward checks passed (3.32s) at length1027, crossing the1024 query-tile boundary, with FP32/BF16 inputs and global/sliding causal masks. Partial KV-head groups preserve head ordering. Two forwards and two actual checkpoint recomputations per case retained FP32 unrepeated KV storage across query tiles. Outputs and all Q/K/V gradients meet the original synthetic comparison tolerances. BF16 differences were exactly zero; maximum FP32 output difference was8.20e-8, gradient difference2.98e-8.

Five actual inherited dtype, geometry, mask, dropout and noncausal rejection paths passed. Actual registry selection chose v3 while BF16 formula/loader aliases remained identical; the prior model factory was a CPU stub, and registry mutations were restored. All evidence and raw commands/stdout/stderr are preserved under `grpo_workstation_lab/experiments/GROUPED_ATTENTION_V3_INDEPENDENT_CPU_REVIEW1`. Initial read-only path lookup mistakes are retained. No CUDA initialized.

## Memory and qualification limits

Grouping at most4 KV heads means at most8 repeated query heads for the stated geometry. Each FP32 repeated K or V tensor at length32768/dim512 is536,870,912 bytes (0.5GiB), versus2GiB with32 query heads. This is a per-materialization calculation; it does not bound total live memory or kernel workspace.

Saved Capacity2 rank2/3 forward failures requested2GiB; truncated traces omit the inner operation. Repeated-KV attribution remains a hypothesis. Their failure receipts and parent cleanup provenance hashes are bound in the JSON. Existing failures are preserved.

CPU tests substitute math SDPA for forced efficient CUDA SDPA and use synthetic short geometries. CUDA numerical behavior/dispatch/memory and real32768 full-model backward remain unqualified. This review grants no optimizer, K6/update/export/resume, policy parity, lease or GPU execution authority. A separate exact CUDA primitive package review and fresh parent admission are required.
