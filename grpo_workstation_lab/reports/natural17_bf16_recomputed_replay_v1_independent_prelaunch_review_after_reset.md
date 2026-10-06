# BF16 natural replay independent prelaunch review after host reset

**Decision: rejected. One P1 finding; prelaunch approval is withheld.**

Completed 2026-10-01T11:27:14.671209+00:00. The interrupted source67 review was continued using the prescribed natural-language diff fallback because this entire lab is untracked. No implementation, old report, candidate, unit, lease or GPU was changed or launched by the reviewer.

## Exact frozen package

- Candidate: `5e3640ac136dd788d2818a40e384908a0166d57fef1dc98edd09c89407de387e`.
- Control SHA256: `dcc126e76d84319f101a45bf11cbe0d96971db9904128ed10797017ef75de77d`.
- Frozen external control plan: `514af4af91f58fd6a390011aa479858b52d9bca0a20f8eaab8cb915b7ad33dc8`.
- Unchanged source58 learner record: `aa1f7743835dfe72cc8fd0fd2157b7031f9c4782ee1e18b9f79ed61d0d03b940`.
- All67 live and candidate archive pins, all58 live and final learner archive pins, duplicate source maps and learner subset matched before and after the CPU checks. Mutable and frozen candidate/control plan bytes were identical. The complete source maps and evidence hashes are in the [machine review](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/natural17_bf16_recomputed_replay_v1_independent_prelaunch_review_after_reset.json); its SHA256 is `331dbddb9436f98530188f9e15cdf23c4ac1d6dd3a360355e91c0343c74e3956`.

## Finding

| Severity | Location (file:line) | Finding |
| --- | --- | --- |
| P1 | `grpo_workstation_lab/orchestration/natural17_bf16_recomputed_replay_monitor_v1.py:15` | The frozen monitor program uses `/usr/bin/python3`, but the new candidate import eagerly requires PyTorch. That interpreter has no `torch`, so the monitor exits before any ownership/resource/stop/terminal audit. |

The selected interpreter is frozen at `candidate_external_controls_plan.json:18` and the identical mutable plan. New monitor line15 imports the candidate; candidate line10 imports the typed policy; policy line6 imports `torch`. The exact planned interpreter was executed:

```text
/usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/natural17_bf16_recomputed_replay_monitor_v1.py --dry-run
ModuleNotFoundError: No module named 'torch'
exit status 1
```

The [full captured traceback](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/NATURAL17BF16RECOMPUTEDREPLAY1/independent_review_after_reset_20261001/planned_monitor_interpreter_stdout.txt) has SHA256 `4d378483a35036626e8459a06b87c11882710cb49543b1428c0b58cf3dceb9a5`. The author saved dry run used `benchmarks/.venv/bin/python`; the independent comparison under that interpreter passes. Thus the seven passing CPU tests and virtual-environment dry run do not verify the frozen support command. A separately versioned control/import repair and an exact planned-command check are required before replay admission. Preserve this rejected frozen package.

## Other inspected evidence and limits

All five new Python files and the inherited factory, scorer, executor and monitor routes were inspected. The nested factory selects BF16 native adapters and the cached typed initializer before the old worker; bindings are restored on exit. The actual scorer requires no-grad, exact183/1/2/92 inputs/action positions, complete trace and source/dtype/factory receipts. The inherited exact terminal/source/journal/empty-cgroup audit precedes BF16 publication, and direct actor gates remain mean0.02/max0.10 nat separately at every prefix. No tolerance was relaxed.

The independent focused suite passed7 tests in1.259 seconds, including six real full60 meta constructions before a mocked loader cutoff, raw companion fixtures, cached-binding restoration, terminal worker faults and a direct first-prefix failure after the older full/suffix gates pass. The worker dry run and virtual-environment monitor dry run also pass. [Captured command results](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/NATURAL17BF16RECOMPUTEDREPLAY1/independent_review_after_reset_20261001/checks_command_results.json) and [full suite output](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/NATURAL17BF16RECOMPUTEDREPLAY1/independent_review_after_reset_20261001/seven_cpu_checks_stdout.txt) bind their exact commands. All numerical, process, profiler and terminal fixtures are synthetic; no checkpoint values, CUDA/NCCL/FSDP load, real policy parity, backward, optimizer, genuine K6 or target length was measured. Effective cgroup/resource/lease/runtime limits were inspected as source contracts, not certified live execution.

Actual passing independently reviewed GEMMATILEDKERNEL2 terminal evidence is also absent (`result.json` does not exist at this review). Its terminal audit is separate. This review cannot grant replay, training or GPU execution authority.
