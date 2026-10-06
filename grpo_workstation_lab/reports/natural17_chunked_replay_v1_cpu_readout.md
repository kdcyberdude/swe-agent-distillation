# NATURAL17 chunked replay: CPU execution candidate

2026-09-30. The new [worker](../adapters/natural17_chunked_replay_v1.py), [executor](../orchestration/natural17_chunked_replay_exec_v1.py), [monitor adapter](../orchestration/natural17_chunked_replay_monitor_v1.py), [manifest](../experiments/NATURAL17CHUNKEDREPLAY1/manifest.json) and [external control plan](../experiments/NATURAL17CHUNKEDREPLAY1/external_controls_plan.json) bind the tiled/chunked activation factory to the actual existing NATURAL17 no-update replay. The package is pending independent review and actual CUDA prerequisite evidence. No GPU model job, real checkpoint-value load or optimizer ran for this candidate.

## Receipt rank correction

Integration found a defect in the frozen v1 binding component: `facts()` returned `rank=32`, overwriting the worker's distributed rank when its fields were merged into a score receipt. Its earlier four CPU checks did not assert that field. The original v1 source and evidence remain unchanged; they do not qualify a runtime scorer.

[Binding v2](../adapters/qat_chunked_replay_binding_v2.py) keeps `rank` for worker 0–5 and records `lora_rank=32`. It reuses the exact original scorer bytecode with an isolated globals mapping that renames the topology fact. The installed original globals remain unchanged. The new terminal checker requires both fields and rejects the original collision.

## Execution and ownership

Before loading weights, the real original constructor selects 1024-token q/v, q-normalization, MLP and rotary chunks with the registered tiled attention backend. Rank 32, alpha 64, frozen base, tied head and original 60 q/50 v topology remain intact. BF16 reduction permission must start and remain at the original `True` setting; this candidate applies no precision intervention.

The original scoring and comparison functions retain all 183 raw action scores, three additional prefix forwards with 1/2/92 actions, and the original 0.02 mean / 0.10 maximum nat gate on all six ranks. Companion receipts record actual efficient operator counts and reject math, Flash or cuDNN fallback. The legacy rank report's `math_sdpa` field remains explicitly nonauthoritative for factory selection. Backward and target-context qualification remain false.

The executor verifies the current systemd invocation, actual main PID/start ticks/cgroup, parent lease and launcher snapshot before starting a zero-restart six-rank child. It archives every pinned source in a separate create-only runtime snapshot and writes exact main start/exit receipts. The existing shared lease launcher also snapshots the entry and its direct factory imports.

The monitor adapter copies the frozen monitor functions into a separate globals mapping. Original monitor bytecode and installed module globals remain unchanged. It substitutes the new source/ownership contract and companion-receipt evaluator while retaining the original pressure, swap, disk, GPU reserve, worker, journal, stop and terminal controls. Actual selected workers must be six distinct processes. Their `/proc` start ticks persist and reject PID reuse. Terminal checks join every full/prefix score, input digest, action position, factory fact, dispatch count and allocator peak to that worker binding, original invocation and manifest.

Both valid numerical failure and success remain distinct terminal classifications. A failed unit with prewritten passing files rejects. No terminal result authorizes an optimizer. The prospective lease retains 900+90 seconds, a 600-second load stall and 120-second forward stall threshold, five-second telemetry, physical GPUs 0–5, no Docker/port, two-GiB GPU reserves and the original allocator/host bounds. This is a short diagnostic package; it does not qualify 32k or 65k memory fit.

## CPU verification

[Eight tests](../tests/test_natural17_chunked_replay_v1.py) pass in 0.475 seconds; [saved stdout](../experiments/NATURAL17CHUNKEDREPLAY1/cpu_tests_final.stdout.txt) retains the actual command output:

- Source, objective, resource, admission and missing CUDA-prerequisite rejection before a child starts.
- The actual new worker reaches the real 60-layer meta constructor and stops at the FSDP loader entrance, then restores all replay/base/constructor bindings.
- Scorer receipts preserve worker ranks 0–5 separately from LoRA rank 32.
- Actual shared-launcher and complete runtime source snapshots bind all factory dependencies; missing sources, replacement invocation and foreign stop reject.
- The executor accepts only the actual original unit identity before a child can start.
- Fabricated live-worker `/proc`/GPU fixtures retain start ticks and reject reuse or duplicate processes.
- Fabricated complete six-rank terminal fixtures recompute parity and suffix gates, distinguish numerical failure and reject prewritten success on a failed unit.
- Changed rank/factory/start ticks/dispatch/BF16 permission/full score vectors reject terminal qualification.

The construction check mocks independent admission, the worker cgroup, CUDA operations, NCCL, memory/device checks and the full binary hash; it cuts off before reading checkpoint tensor values. Scorer/profiler fixtures and all terminal scores, GPU rows, worker identities and allocator values are explicitly fabricated. These tests establish routing, source and receipt filters, not CUDA kernels, real QAT numerical parity, FSDP execution or memory measurements. CUDA remains uninitialized.

The first six-test run had one error because a mocked review fixture omitted the newly required control digest; it passed after that fixture was supplied. Six- and seven-test intermediate passes are preserved in the frozen record, followed by the final eight-test pass. No GPU attempt occurred. Both worker and system-Python monitor dry runs pass against the final source package.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_natural17_chunked_replay_v1 -v
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/natural17_chunked_replay_v1.py --output-dir /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/NATURAL17CHUNKEDREPLAY1 --dry-run
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 grpo_workstation_lab/orchestration/natural17_chunked_replay_monitor_v1.py --dry-run
```

## Remaining gates

[Frozen CPU record](natural17_chunked_replay_v1_cpu_candidate.json) binds the final sources, manifest, control plan and test stdout. Independent review must bind the exact candidate control digest. Execution also requires a hash-bound, independently reviewed actual `GEMMATILEDKERNEL1` result covering both GPU architectures and all four numerical/forward/recompute/backward cases. Those prerequisite artifacts do not exist yet; the package rejects execution. Fresh parent admission and original-invocation monitor/telemetry activation remain required after those gates.

Actual natural-action parity, complete model/FSDP forward/backward and measured memory, real K=6 rewards/update/export/synchronization/checkpoint/resume/held-out evaluation, 32768-input plus 32768-output serving and faithful compaction remain open. The complete controlled inference comparison and native harness study remain separate required campaign work. No completion or hardware-wide infeasibility finding follows from these CPU results.
