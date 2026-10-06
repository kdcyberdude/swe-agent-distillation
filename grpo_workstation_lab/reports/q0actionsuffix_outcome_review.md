# Q0ACTIONSUFFIX independent outcome review

**Result: completed six-rank learner-only suffix-invariance diagnostic. All eight archived generated-action positions pass its predeclared 0.02 mean / 0.10 maximum nat comparison on both GPU types. This does not reopen the real optimizer gate.** `experiments/Q0ACTIONSUFFIX/heartbeat.json` is inactive; `orchestration/state.json` records `Result=success`, ended 18:13:13 UTC. Six exclusive rank reports exist and `unit.log` has the intended six PCI/UUID preload receipts without a recorded traceback.

## Exact case and numerical audit

The launch snapshot contains seven source/manifest copies; I rehashed all seven against `launch.json` and found no mismatch. The probe checked the unchanged Q0S2 frozen cases SHA256 `19d3fd1d...a8c7bf6` and live capture SHA256 `ae4eea05...c5de47b4b`. Every rank reports the same 2,048-token prompt case, captured eight output IDs `[100,45518,107,101,48,6639,236787,42422]`, combined token-ID SHA256 `03044d22...2c24357f`, local packed-source SHA256 `1b9b1d62...ddc464ed0`, zero rank-32 q/v adapter, math SDPA, and no update (`rank_0.json` through `rank_5.json`). The pinned source and files are provenance, not resident tensor attestation.

For action `j`, the target position is exactly `2048+j` and the isolated input length is `2049+j`; `benchmarks/resum_training.py:268-289` scores ID at position `p` from hidden `p-1` with softcap 30. I independently checked all 48 saved rows for these positions, lengths and `full-prefix` signed-delta arithmetic. Each rank performs one full 2,056-ID forward and seven shorter prefix forwards; the eighth action's prefix equals the full input, so its delta is necessarily zero. The within-type rank reports are bit-for-bit identical.

| GPU type / ranks | Mean absolute suffix delta (nat) | Maximum (nat) | Maximum action |
| --- | ---: | ---: | ---: |
| 5090 / 0,1,5 | 0.000000635104 | 0.000003814697 | first, target position 2048 |
| 4090 / 2,3,4 | 0.000001133885 | 0.000007152557 | first, target position 2048 |

Both are far below the predeclared diagnostic limits; the last guaranteed zero modestly lowers the eight-action means. The first seven shorter-prefix means would be about `7.26e-7` (5090) and `1.30e-6` (4090) nat, also small. This is evidence that appending the **seven later generated IDs** leaves these eight selected learner action scores nearly invariant at this one prompt length, under zero adapter and forced math SDPA. It is consistent with, but does not prove, causal safety for all SRE trajectories. It does not erase Q0PREFIX's large **prompt**-position differences; the two experiments score different positions/contexts. The first full-action score itself differs by about 0.03923 nat between 5090 and 4090, which this within-rank suffix comparison does not explain.

## Resource and admission limits

`telemetry.jsonl` has 124 samples from 18:02:14 to 18:12:42 UTC. Peak sampled GPU memory used was 20,092 MiB on 5090s 0/1, 19,815 MiB on 4090s 2/3/4, and 22,155 MiB on 5090 GPU 5. Peak process CUDA reserved was 18.688 GiB on ranks 0–4 and 20.531 GiB on rank 5. Sampled cgroup memory peaked at 13.05 GiB, cgroup swap stayed zero, and host available memory remained at least 207.97 GiB. These peaks stayed below the revised manifest's by-index estimates `[23,23,21,21,21,23]` GiB; sampled telemetry can miss transients. The run used its 1,800-second bounded unit, no Docker slot, no gradient or optimizer step.

This was an archived Q0S2 eight-token case and compared learner prefix against learner full replay only. It did **not** compare current live serving probabilities, nonzero rank-32 adapters, naturally longer actions, additional pre-action contexts, compaction, true 32,768+32,768 stress, or a real K=6 update. Q0LIVE's failed numerical screen and `configs/action_parity_contract_v2.json`'s prospective fresh-case requirements remain in force. No optimizer admission follows.
