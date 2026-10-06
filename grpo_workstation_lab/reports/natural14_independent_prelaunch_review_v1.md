# NATURAL14 independent prelaunch review

**Verdict: PASS for one bounded natural-token diagnostic, subject to fresh parent resource admission.** This approval does not qualify K=6, a learner update, compaction, or the 65,536-token stress case.

Proposal SHA256 `89103e0b6ab52431da38c2273cc7388f4ef4055518a330b85407c27410cab008` matches current bytes. All 17 proposal file hashes match, including manifest, controls, actor, monitor, resident launcher, terminal gate and tests. The resident launcher pins the installed vLLM arg parser, scheduler, config, parallel and multiprocess-executor source bytes. It also pins the unchanged strict capture tap SHA256 `f4430d6c71cbd03272a130c8fee74258c504c6771a489747587f1d050ff43988`.

The v13-to-v14 serving argv comparison is exactly one appended `--no-async-scheduling` flag. Installed `vllm/engine/arg_utils.py` registers `--async-scheduling` using `argparse.BooleanOptionalAction`, so its negative spelling is valid. Installed `SchedulerConfig.async_scheduling` defaults to `None`; `VllmConfig` enables it for a supported executor absent incompatible options, and the selected multiprocess executor reports support. The unchanged tap rejects true `async_scheduling`. NATURAL13's exact rejected predicate was not individually logged, so this remains a source-backed causal hypothesis until the live v14 request. The strict guard must stay intact and any second HTTP 500 must be preserved rather than bypassed.

The parent launch retains create-only private `actor.log` staging before the GPU lease, create-only receipts before support starts, one automatic actor admission, root `/tokenize`, `/v1/chat/completions`, one natural sampled token, exact QAT checkpoint, rank-32 serving capacity with no loaded adapter, PP3 physical RTX5090 GPUs0/1/5, port8023, 900-second service cap, 90-second stop, 10-second reconciliation margin, zero swap and no Docker slot. CPU fault tests cover stale unit ownership, ambiguous/late actor creation, support launch failures and source tampering.

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural14_parent_launch_v1 -q
Ran 26 tests in 4.542s — OK

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural14_resident_launcher_v1.py --dry-run
exit 0; exact argv includes one --no-async-scheduling

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural14_parent_launch_v1.py --dry-run
exit 0; cpu_preflight_only
```

Parent must freshly reconcile NATURAL13 and live leases, attest GPUs/port/units/source hashes, and alone authorize any GPU launch. No GPU, Docker, service, actor or token was launched by this review.
