# Q0H architecture trace result

Q0H completed with unit `Result=success` and zero exit on 2026-09-28 at about
16:34:46 UTC. The result is
`experiments/Q0H/arch_parity.json` (SHA256
`7eacbe3440e285f4c39ef34c6d70ac88ae0b6562be514aec860cc0f97c06cf2f`).
It contains six rank records, 182 selected-vector forward stages and all 15
GPU-rank pairs. Sampled assembled frozen-weight sentinels and selected tied
embedding rows matched across all ranks; all 110 observed LoRA B matrices were
zero. The source file hash was checked against the prior inventory manifest
and file size, not recomputed during this probe.

The three 5090 ranks matched one another exactly at every captured stage, as
did the three 4090 ranks. The input embedding capture matched across types.
Every cross-type pair first differed at `layer_00.attention`: maximum absolute
selected-vector difference 0.0625 BF16 units, RMS 0.001705. At `final_norm`
the corresponding values were 2.25 and 0.160505. The same two selected-token
log probabilities were `[-12.110896, -6.564723]` on 5090s and
`[-12.225048, -6.625629]` on 4090s, differences 0.114152 and 0.060906 nat.
The mean loss difference matches Q0B's approximately 0.08758 nat. Within-type
exactness and cross-type structure make random rollout input mismatch unlikely
for this fixed eight-token test; the first module boundary does **not** isolate
the internal attention operation or establish which type matches QAT vLLM.

All ranks used the same eight IDs, training mode, math SDPA, rank-32/alpha-64
q/v LoRA with zero B, and no optimizer. The largest CUDA reserved amount in
the rank records was 18.406 GiB on 5090 rank 5. Forty-seven 10-second telemetry
samples observed a peak of 19,979 MiB total GPU used on physical GPU 5,
minimum host available memory 208.01 GiB and zero swap. End-to-end elapsed
time was about 468.5 seconds, mostly the six-rank model load.

This is a two-position, eight-token **diagnostic**. It does not prove that all
hidden states or all base weights match, that an update is safe across GPU
types, efficient attention works past the 1,024-token sliding boundary, or
that learner and serving scores agree. Q0A8 next compares math SDPA and Flex
forward/backward on the same loaded QAT-effective base at eight tokens. A
subsequent controlled operation-level layer-0 test may be needed to identify
the cross-architecture arithmetic source before mixed-architecture training
is promoted.
