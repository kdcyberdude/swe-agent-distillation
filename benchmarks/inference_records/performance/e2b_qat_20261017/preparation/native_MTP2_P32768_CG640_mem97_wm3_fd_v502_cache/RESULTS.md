# Independently closed native MTP2 short screen

The original GPU job exits0 without timeout/resource violation after864.061696s.
The original strict CPU audit exits0 without timeout/resource violation after
36.108662s. It verifies1,028GPUsource pins,21hardware files, all six nativeMTP2
ledger/caller bindings and fresh current-policy witnesses. Full-campaign
preemption deltas are zero on every rank; full-campaign context and task
failures are zero. [closed_audit_v502_cache.json](closed_audit_v502_cache.json)
and[per_gpu_work_v502_cache.json](per_gpu_work_v502_cache.json) are authoritative.

| Fixed120s after480s warm-up | Independently closed result |
| --- | ---: |
| Native-step useful BF16-reference MFU |48.6593–48.9479%|
| Native-step uncached prefill |97,215.875tokens/s|
| Native-step sampled generation |16,408.200tokens/s|
| Six-board mean power / observed energy |2,943.238W /353,188.589J|
| Aggregate DRAM read / write |2,123.614 /599.541GB/s|

All six same-window DRAM/PCIe coverage checks and board-power coverage pass.
PCIe percentages and independent NVMLKB/s retain their original native units
in the closed report. Board energy excludes host energy. Native-step minute
bounds are48.4440–49.2892% and48.3376–49.1436%; neither lower bound exceeds50%.

Completed-call rates remain separate:68,318.808prefill/5,448.267generated
tokens/s. Their broad call-boundary FLOP bounds are not native-step MFU.
Contained-call prompts span792–30,415tokens under the unchanged32,768combined
ceiling. No uniformly full32K claim follows.

This is the best independently closed short-screen bound so far; the prior
four-draft control is47.5678–47.7777%. Dynamic trajectories/work mix differ, so
that comparison is not an equivalent-work causal speedup or quality result.
All1,675completed/partial attempts and3,350snapshots are retained by the original
audit. Population quality, continuous600s with all ten minute bounds above50%,
and equivalent-quality whole-job time/energy remain unverified. The goal is
active. The original preliminary result and all earlier failures remain intact.
