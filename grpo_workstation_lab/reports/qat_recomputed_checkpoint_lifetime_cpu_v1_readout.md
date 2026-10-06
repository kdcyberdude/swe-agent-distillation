# Nested checkpoints: CPU saved-input storage lifetime

## Observed result

[One bounded CPU probe](../experiments/RECOMPUTEDCHECKPOINTLIFETIMECPU1/result.json) exercised the nested MLP/q/v/q-normalization factory, installed non-reentrant layer checkpoints and the actual segmented-loss/backward entry. It used a synthetic 60-layer BF16 base and activations, rank32 FP32 adapters, lengths 65 and 129, and both default saved-tensor hooks and `save_on_cpu`. Both modes ran on CPU; the historical `gpu` label denotes the default context. CPU math attention replaced the efficient CUDA primitive.

The observer followed native `StorageImpl` lifetime through `StorageWeakRef`. An alias control confirmed that deleting the original tensor leaves its shared storage alive until a detached alias is also deleted. This tracks storage ownership across tensor aliases; it does not measure OS RSS or allocator caches.

| Length | Context on CPU | Before backward | After backward, caller retained | After GC, caller retained | After observer return |
| --- | --- | ---: | ---: | ---: | ---: |
| 65 | Default hooks | 60 / 124800 bytes | 1 / 2080 bytes | 1 / 2080 bytes | 0 |
| 65 | `save_on_cpu` | 60 / 124800 bytes | 1 / 2080 bytes | 1 / 2080 bytes | 0 |
| 129 | Default hooks | 60 / 247680 bytes | 1 / 4128 bytes | 1 / 4128 bytes | 0 |
| 129 | `save_on_cpu` | 60 / 247680 bytes | 1 / 4128 bytes | 1 / 4128 bytes | 0 |

The counts are distinct saved layer-input storages. In all four cases, 59 of 60 expired immediately after default backward, while the inspected caller still held its loss graph and other locals. Forced GC did not release the survivor. All 60 expired after the observer function returned, before the subsequent GC sample. The layer and owner of the survivor were not identified. Return also releases policy and other locals; this does not prove that deleting loss alone while keeping the policy releases it.

All trainable gradients were present and finite, with at least one nonzero adapter gradient; frozen-base gradients were absent. Each case recorded 120 layer prehook calls, 180 attention primitive calls including recomputation and 73 saved-tensor unpack calls. The synthetic topology selected 60 of each nested module; the actual model has 50 v projections. No real checkpoint values, CUDA, FSDP or optimizer ran.

## Execution evidence

The [manifest](../configs/recomputed_checkpoint_lifetime_cpu_v1.json) binds 53 source files, including the new observer and installed checkpoint/native storage implementations. All files were checked before and after execution and against the archived parent snapshot. The command hides CUDA and uses the existing benchmark Python environment, two CPU threads, zero GPU/Docker/port reservations, an 8+32 GiB host request and 120+20-second unit bounds.

The probe ran once, completed successfully in 2.202 worker seconds and had no failed or repeated scientific attempt. [Parent terminal accounting](../experiments/RECOMPUTEDCHECKPOINTLIFETIMECPU1/parent_terminal_summary_v1.json) binds the original PID 554457, start ticks 4816981 and invocation `40a541108fd34978b0185ded01e073a3`, plus raw result, manifest, source archive, admission, launch, log and journal hashes. The unit is inactive with MainPID 0, the original process and cgroup are gone/empty, and its lease is reconciled. Systemd terminal MemoryPeak is unset; a full host-memory peak is not qualified.

## Correction to the serialized estimate

The [prior serialized schedule estimate](qat_serial_segment_schedule_v1_cpu_readout.md) assumed that backward releases all saved inputs before the next round. The new fixture does not support that assumption while the caller remains active. Its prior source and report remain frozen; [this source-bound assessment](qat_recomputed_checkpoint_lifetime_cpu_v1_assessment.json) records the correction.

If the same one-survivor pattern occurs on each rank and one previous round overlaps a new round, a conservative saved-input expression for one long segment plus five two-token pads is `(L + 10) * 61 * 5376 * 2` bytes: 60 current layer inputs plus one prior input per rank. This assumes prior/current long lengths are at most `L`, only one prior round overlaps and there is no next-round prefetch.

| Maximum real length | Current round only | Hypothetical one-round overlap | Overlap + prior 40 GiB reserve |
| --- | ---: | ---: | ---: |
| 32768 | 19.694 GiB | 20.022 GiB | 60.022 GiB |
| 65536 | 39.381 GiB | 40.037 GiB | 80.037 GiB |

These are conditional expressions using the real model width, not observed host or GPU peaks. On CPU, `save_on_cpu` returns aliases; a real device-to-host copy may have a different lifetime. The survivor cannot yet be assigned to a host copy or a GPU input. Model weights/staging, other activations, live outputs, recomputation, allgathers, workspaces, adapter/optimizer/gradient state and transfer overlap are omitted. Physical RAM is 246.952 GiB; an expression below that value does not establish full-model fit. The existing default GPU saved-input exclusion remains unchanged.

## Required next evidence

Independently review the exact tiled primitive and [new nested-factory no-update replay package](natural17_recomputed_replay_v1_cpu_readout.md), then obtain actual tiled CUDA qualification on both GPU types and the unchanged 183-score natural-action parity gate. The existing authorization request for independent reviewers remains unanswered.

A separate BF16 rank32 training entry must select the nested factory, explicit CPU activation offload and justified serial schedule. It must demonstrate segment-scope cleanup with the policy retained and measure real host-copy/GPU input lifetimes before the next round, together with FSDP collectives and wall time at 32768 and a justified 65536 case. Genuine K6 verifier rewards, zero-variance handling, real update/export/synchronization/resume/pilot/held-out evaluation, full controlled inference and actual 32768 input plus 32768 output in one call remain required.
