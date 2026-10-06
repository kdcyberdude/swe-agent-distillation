# Kernel6 independent terminal primitive review

Decision: **APPROVED for the observed FP32-work CUDA primitive only**.

Marker: `APPROVED_GEMMATILEDKERNEL6_TERMINAL`.

## Exact observed attempt

- Actual manifest SHA256: `5869505a7c6c073f08df9eddb48c15739b02fd46485e9be38026ed365e4f6a6a`.
- Actual result SHA256: `06459bd44e64d2f2e707b7f1152248465c224bcc0043be925e76363d3691166b`.
- Immutable parent terminal summary SHA256: `17f08aaea28f2f64e2e5f680db11c74aa27a5c8983f228201346bc29c3d6053b`.
- Frozen candidate SHA256: `4ace84146a769c20063e3568e5e0e26587a10725af0a4bbceadd8029db7c3d15`; control SHA256: `226a44fc245d0ef70e9846dbc883cb7eede45540148e8edb8354a7692ff38101`.
- Original PID **188486**, start ticks **1945197**, invocation **8d9fcd2052a040c3ba8105be576729a3**, unit `grpo-lab-gemmatiledkernel6.service`.

All 17 live, candidate archive and parent runtime archive source pins match the approved source map before and after the audit. Original 12 sources remain unchanged. The exact prelaunch approval, parent admission, bounded launch argv/code snapshot, original identity, start, four case starts/case JSON/tensor archives and result are hash-bound and consistent. No failure artifact exists.

## Raw tensors and original gates

Every case's 13 tensors has the expected shape/dtype and finite values. Q/K/V, float32 upstream and full/sliding masks regenerated from the original CPU seeds are **exactly equal** to captured inputs. BF16 output and every BF16 Q/K/V gradient are compared with the captured forced native BF16 MATH-SDPA CUDA reference. CPU recalculation independently passes the original strict gates. Saved CUDA statistics agree with CPU statistics within an audit-only mean reduction bound of 1e-7, with largest observed difference **4.65661287308e-10**; all maxima match exactly. This bound reconciles saved statistics and does not change scientific acceptance.

Output mean/max gates remain **0.01 / 0.05**. Every Q/K/V gradient mean/max gate remains **0.05 / 0.5**. Several maxima are exactly **0.5**, which passes the original inclusive `<=` gate and provides no margin at that bound.

Values below are mean absolute error / maximum absolute error.

| Physical GPU | Original case | Output | Q gradient | K gradient | V gradient | Efficient forward / backward |
|---|---|---|---|---|---|---|
| 0 | full_offset_tail | 7.51045206e-07 / 0.015625 | 1.18492235e-05 / 0.5 | 0.0122995609 / 0.5 | 0.00274556153 / 0.125 | 4 / 2 |
| 0 | sliding_offset_unaligned | 5.03226374e-07 / 0.015625 | 6.05264722e-06 / 0.25 | 0.00409585517 / 0.5 | 0.00113242376 / 0.0625 | 4 / 2 |
| 2 | full_offset_tail | 7.51433447e-07 / 0.015625 | 1.18799035e-05 / 0.5 | 0.0122995004 / 0.5 | 0.00274565211 / 0.125 | 4 / 2 |
| 2 | sliding_offset_unaligned | 5.13103942e-07 / 0.015625 | 6.01409147e-06 / 0.125 | 0.00409591338 / 0.5 | 0.0011324354 / 0.0625 | 4 / 2 |

The source-bound actual candidate trace contains four efficient forward calls (including two checkpoint recomputations) and two efficient backwards in each case, with no math/flash fallback. Aggregate counts are 16 / 8. GPU0 is RTX5090 and GPU2 is RTX4090. Original length1025/dim512/full causal and length1027/dim256/window1024 cases, head geometry, seeds, scale, query chunk1024 and upstream remain unchanged.

Raw tensor SHA256s:

- `gpu_0_full_offset_tail.pt`: `ccf53719993849a2246fa877b3c1bb21929b4772285edd596e49452c016ff80f`.
- `gpu_0_sliding_offset_unaligned.pt`: `d3db3006fc185550f9d3fa1481fe475177bd416afea63ceb3608cd4a8749a2cd`.
- `gpu_1_full_offset_tail.pt`: `bc6e4a4eadee717cd60bb562667f4ea9575894e1a7910bb83899c2af45abc8b4`.
- `gpu_1_sliding_offset_unaligned.pt`: `69b3250230d953ac147366c76c26b6f5e29cfddde05a4ff6d20707719980b67e`.

## Resources and terminal cleanup

Actual original identity records CPU2 quota, MemoryMax34GiB, swap0, runtime300 plus stop90 seconds, no restart and control-group kill. The pinned worker's strict effective kernel-cgroup/source/parent archive/lease checks precede the start receipt; the original cgroup is now gone. Fresh observation confirms original process gone, no original probe process, original cgroup absent, ended unique lease and original PID absent from GPU compute processes. The immutable subsequent admission snapshot at **2026-10-01T12:22:09.592269+00:00** records both selected GPUs clear and no active lab leases, before later approved services reused them. Current GPU activity belongs to subsequent jobs and was not required to be absent for this historical audit.

The journal matches the saved original invocation and current boot, with one original start and one terminal resource event, no restart/failure/timeout message, and **5.632274 seconds** between those events. It records 5.857 seconds CPU and 0B swap peak; its 11.0M memory peak is retained as a journal observation, not a full host RAM measurement. Maximum reported CUDA allocator peak is **963208704 bytes**, below the original 2GiB allocator cap. Lease reservation lasted **333.090059 seconds per selected GPU**, or **666.180118 reserved GPU-seconds**; this is distinct from the active unit interval.

The successful transient unit was collected: current InvocationID is empty. Current `Result=success` / `ExecMainStatus=0` placeholders are not used as original exit evidence, and no separately retained original numeric exit code is claimed. Terminal approval rests on all original result/case receipts, exact source/ownership, same-invocation current-boot terminal journal, no failure and independently verified cleanup/admission chronology.

A preliminary read-only state query failed by treating completed experiment IDs as objects. Its failure is preserved; the corrected audit reads the actual `leases` records and completed ID list. No GPU/CUDA work or existing artifact mutation was performed by this reviewer.

## Limits

This qualifies only the tested **FP32 attention-work/BF16 input-output primitive** and its efficient checkpoint recomputation/backward on these two GPU types and small cases. It does not qualify checkpoint/model values, full-model policy parity, 32768 input plus32768 generated tokens, target backward memory/time, GRPO/K6, optimizer/update/export/sync/resume or training quality. External autocast contexts are outside this scope. Kernel2 remains a preserved numerical failure. Source58's existing policy/replay route registers attention v1; separate matching BF16 factory/learner/replay sources using this reviewed algorithm are required before model admission. No GPU lease or execution authority is supplied by this report.

Evidence: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL6/independent_terminal_review_v1`. Reviewed UTC: 2026-10-01T12:37:50.445827+00:00.
