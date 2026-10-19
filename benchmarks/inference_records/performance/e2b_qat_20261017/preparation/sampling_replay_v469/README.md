# Reconstructing native first-divergent sampling draws

CPU470 exits0 after2.05seconds and reconstructs all20captured first-divergent
draws from10cases in the [verified native pair](../native_sampling_v460/README.md).
Both engines have the same represented prefix, absolute position31496,
seed42, temperature0.2/top-p0.95 and next one-hot proposal106 in this cohort.
Original BF16 target logits, converted to FP32 as the installed sampler does,
produce the actual different tokens under the same position-keyed draw.

In case0, token107's raw logit changes25.875→25.75 between the native engines,
while token1 stays25.625. With temperature0.2and the same Gumbel vector, the
winner changes107→1. This supports upstream-logit sensitivity rather than a
missing seed. It does not locate a responsible kernel or establish quality loss.

The [complete reconstruction](../../runs_native_sampling_replay_CPU_v470/worker/results/replay.json)
records every selected row, seed, temperature, position, proposal, raw top8,
actual token and reconstructed FP32/FP64-log winner. Each winning token's
original target probability exceeds the entire5%top-p removal budget. Thus
filtering only the low-probability tail cannot remove these winners under the
declared nucleus semantics. The unfiltered one-hot residual is reconstructed;
actual processed logits and GPU masks were not captured. Defaults for additional
bias, penalties and reasoning transforms are inferred from the original phase
parameters and source. CPU logarithms are not bitwise GPU transcendental proof.
The other13different requests' first divergences fall outside the captured
cohort; the one matching request remains matching.

Six CPU regressions pass, including three official
[Random123 integer vectors](https://raw.githubusercontent.com/DEShawResearch/random123/main/tests/kat_vectors).
The pinned image's exact ten-round Philox and nested flipped-Gumbel code is
retained; the [Triton documentation](https://triton-lang.org/main/python-api/generated/triton.language.randint.html)
and [current primary source](https://raw.githubusercontent.com/triton-lang/triton/main/python/triton/language/random.py)
corroborate the integer stream. Installed source hashes are authoritative for
this run. The initial source-extraction path failure is retained separately;
the corrected extraction uses the established dist-packages root without CUDA.

The [prospective contract](prospective_contract_v469.json) bounds the queued
reconstruction at2CPUs/8GiB/180seconds, under300MiBinput hashing and1MiBoutput,
with no GPU or inference. Source snapshots, all original logits, phase metadata,
receipts and failures remain intact. No sampler, arithmetic, precision, serving
policy or quality gate changes. The result strengthens the reason for the
[prepared shared-model graph comparison](../shared_KV_graphs_v466/README.md),
which remains unqueued below its unchanged20GiBAlex startup guard. The full ADK
system-disk placement exception is still pending.

No new prefill/output throughput, power/bandwidth, task-quality or useful-MFU
result is promoted. Best short ADK MFU remains36.45–36.51%; sustained>50% and
zero-loss task quality remain unverified.
