# Native pip input restoration

CPU474 exits0 after33.73seconds. It rebuilds the native pip seed in the same
pinned image after historical cache retirement, then runs the original
native/seeded/native witness without changing its gates. All509 retained source
files and three prefix-rebased entrypoints match the old distribution. All4,950
full nested bytecode comparisons pass across ten private environments, including
filename, line and exception metadata. CLI, package inventory, mutation isolation
and private-file checks pass. No model, GPU or grader is involved.

The rebuilt seed has a new explicit manifest identity; timestamped bytecode and
installation RECORD bytes are not claimed to match the retired seed. Native
bootstrap medians are1.601/1.607seconds around the0.275second seeded median.
These standalone CPU timings do not establish a serving speedup or MFU gain.
The actual frozen preload and two-fork witness also passes as CPU477 before
the full setup16 serving screen is admitted.

See the retained [audit](../../runs_native_bootstrap_restore_CPU_v474/worker/results/audit.json),
[run specification](../host_supply_restored_v476/run_spec_v476.json), and
[preload witness](../host_supply_restored_v476/preload_witness_v477.json).
