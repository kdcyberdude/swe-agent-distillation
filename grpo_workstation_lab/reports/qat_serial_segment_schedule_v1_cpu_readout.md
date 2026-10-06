# Serialized segmented GRPO: CPU schedule and collective evidence

## Candidate

[The opt-in schedule](../adapters/qat_serial_segment_schedule_v1.py) keeps six distinct rollouts of one task, their advantages, action-count denominators, original segment objects and original rank ownership. For flat segment index `i`, rank `i % 6` executes that segment; the other five ranks execute a two-token, one-action pad with zero advantage. It expects upstream validated rollout/segment data. Every rank performs backward and the same collective sequence in each round. The production updater and frozen GPU packages still use their existing schedule.

The actual updater's segment loss divides by `C=6`. Multiplying each local loss by six and averaging gradients across six ranks leaves each real segment's original contribution. Each real segment occurs once. Padding contributes zero. The tradeoff is more synchronized rounds: `Nsegments` instead of `ceil(Nsegments / 6)`, with more padding forwards, backwards and parameter communication.

## Observed checks

[Three CPU checks](../tests/test_qat_serial_segment_schedule_v1.py) passed in 0.824 seconds: exact layout/ownership/short padding, actual segmented-loss and all adapter-gradient agreement with the separate FP64 full-vocabulary reference, and invalid group/rank rejection. These original checks were not rerun to write this report.

[The six-worker CPU probe](../experiments/SERIALSEGMENTGLOO1/parent_terminal_summary_v1.json) then ran once through the shared lease launcher with zero GPUs, CUDA hidden, Gloo, six CPU threads, a reserved port and 120+20-second bounds. Each round independently reduces local gradients by SUM/6 and adds them to separate totals; already accumulated gradients are never reduced again. All six distinct worker receipts bind the manifest, nine archived local source files, original systemd invocation, worker PIDs/start ticks and service cgroup.

- Seven real synthetic segments occupy seven rounds, with 35 two-token pads. The previous layout needs two rounds and five padding slots for this fixture.
- All six workers have identical loss and gradient hashes. Loss is 0.0844596723715464 versus independent reference 0.0844599766417263; absolute error is 3.043e-7. Maximum absolute adapter-gradient error is 6.047e-6, within the existing 3e-5 absolute/relative checks.
- Adapter-gradient norm is 26.091608; gradients are finite/nonzero, frozen-base gradients absent, and optimizer steps zero. Worker durations are 1.348–1.365 seconds. These tiny CPU times do not predict full-model GPU duration.
- The unit ended successfully with MainPID 0; workers are gone, the cgroup is empty/absent, the port is bind-free and its lease is reconciled. No scientific probe failed or was retried. A late attempt to persist a separate live parent handle refused the already-cleared InvocationID and wrote no file; the original immediate observation and six runtime receipts are retained.

Systemd's terminal MemoryPeak is unset and its journal reports 12.5M peak/zero swap. Those raw values are preserved; they do not qualify total worker allocator/host memory. The probe uses a synthetic FP32 frozen base with rank32 adapters, seven short segments and controlled mixed binary rewards. It exercises CPU collectives and the actual loss entry, without actual Gemma values, CUDA, FSDP or an optimizer.

## Conditional saved-input envelope

The [prior checkpoint evidence](qat_checkpoint_storage_cpu_v1.json) observed 60 distinct BF16 layer-input storages. Applying its same real-width assumption, serialized per-round saved inputs total `(L + 5 * 2) * 60 * 5376 * 2` bytes. This assumes backward releases those buffers before the next round, without retained graphs or asynchronous next-round prefetch.

| Maximum real length | Six simultaneous long inputs + 40 GiB reserve | One long + five two-token inputs + 40 GiB reserve |
| --- | ---: | ---: |
| 32768 | 158.125 GiB | 59.694 GiB |
| 65536 | 276.250 GiB | 79.381 GiB |

Observed physical RAM is 246.952 GiB. At 65536, the serialized saved-input component alone is 39.381 GiB. These expressions omit host weights, staging copies, other activations, recomputation, workspaces, allgathers, optimizer, retained gradients and transfer overlap. A value below physical RAM proves no full-model fit. The prior default GPU saved-input exclusion still applies to that storage layout. This candidate changes the scheduling assumption behind the simultaneous six-long host limit.

## Required next evidence

[The source-bound assessment](qat_serial_segment_schedule_v1_cpu_candidate.json) retains exact commands, hashes, assumptions and remaining requirements. Independently review a new entry binding the nested MLP/q/v/norm factory, explicit CPU activation offload and scheduling choice; require actual tiled CUDA qualification and unchanged 183-score natural-action parity before full-model admission. Measure real BF16 rank32 32768 backward, then a justified 65536 case, including host/GPU/D2H lifetimes, FSDP collectives and wall time. Genuine K6 verifier rewards, update/export/policy synchronization/resume, held-out quality, the complete controlled inference comparison and actual 32768-input plus 32768-output serving remain open.
