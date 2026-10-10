# Held fixed large-SFT placement policy

The policy assigns the longest three intact examples in each unchanged global batch to RTX5090 ranks0/1/5, and the other three to RTX4090 ranks2/3/4. It sorts by descending input length, using the original example index to break ties, and assigns in rank order `[0,1,5,2,3,4]`. This simple heuristic is not timing-optimal; expected gain is unknown. The original GPU UUIDs, global batches, loss objective, optimizer schedule and memory caps remain pinned. No training route or GPU experiment is implemented.

| Original batch | Original example indices assigned to ranks0–5 | Input lengths assigned to ranks0–5 |
|---|---|---|
|0|1,2,5,0,3,4|1924,1847,1524,1434,1225,1627|
|1|1,2,4,3,5,0|1812,1665,1494,1423,1294,1524|
|2|3,2,5,0,4,1|1877,1789,1581,1530,1308,1696|
|3|1,5,0,2,4,3|1952,1934,1784,1506,1303,1933|
|4|5,1,2,3,0,4|1950,1851,1617,1581,1482,1786|
|5|3,5,1,2,4,0|1935,1749,1600,1506,1253,1614|

The machine-readable policy is authoritative for these six rank-index bijections. It pins the1192865-byte original JSON, all six canonical global batch hashes,36 unique instance IDs, exact input-ID digests, each supervised suffix's positions/digest, loss_start, lengths and target counts. No token, target position, example, batch membership or global normalization changes. Warmup0 uses batch0; productive updates1–6 use batches0–5 after the original initializer/AdamW reset before update1.

The actual CPU44/math1/CUDA-disabled proof passed77 checks in0.035313s. It read the actual token document exactly once, verified SHA256 `0c72e3f0ea50e61c16c287a0b56c7e040c8c24eca0844ebed61496d8c2747fa8`, exercised the real CPU-only BatchSchedule and proved identical exact-rational coefficients for every supervised-token loss after unchanged world6 scaling and collective mean. The bounded read ledger records1,333,058B of fixture/source/provenance; the proof also hashes its own small source once separately. Limits were512MiB,60s and32MiB; no framework, safetensor, raw trace, GPU, queue or learner update was used. The script rejects existing outputs to prevent an unnecessary second document pass.

All inputs are below2048 tokens. Original training memory caps stay30,720MiB on RTX5090s and22,528MiB on RTX4090s. Rank0's largest assigned length rises from1784 to1952; even where a candidate maximum is smaller, memory fit is unknown until measured. The policy does not infer fit from length alone or reserve resources. Moving inputs across architectures changes contractions, shards and floating-point reduction order; this needs a distinct numerical/reduction cohort, a genuine update and appropriate matched quality/performance qualification. Numerical, pilot, broader quality, performance and hardware-limit flags remain false. Overlapping NCCL residence and attention intervals are motivation only, not a percentage-gain estimate.

Policy SHA256: `c7313797267eca517798b518ad26474f53320757a3d7c935484d152a5fb01b31`. The parent owns any future immutable route, source/AP/MF/ownership admission and controlled GPU comparisons. The existing large-SFT varying-batch source only accepts original assignment and its later batches bypass the old balanced order; this file does not enable that old mode.
