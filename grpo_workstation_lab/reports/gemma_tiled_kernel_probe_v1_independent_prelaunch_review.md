# GEMMATILEDKERNEL1 independent prelaunch review

Decision: **BLOCKED_PRELAUNCH**. The frozen candidate is not approved for a GPU launch. Two admission defects must be repaired and independently reviewed. This review does not qualify CUDA kernels, model policy parity, natural backward, training, an optimizer, or target context lengths.

Observed UTC: 2026-10-01T03:18:32.634635+00:00

Repository: `/home/kd/Desktop/proj/gemma_swe`.
Candidate manifest: `grpo_workstation_lab/experiments/GEMMATILEDKERNEL1/manifest.json`.
Candidate manifest SHA256: `b2858dd810f8f42198c8e00f3e4bca8255a7b5d68b98f4699fc24aa800aae16c`.
Review mode: natural language fallback after independently computing the normal branch diff. The current branch is `main`; `origin/HEAD` resolves to `origin/main`; HEAD is `8ca3e9e`. Both `git diff --name-only main...HEAD` and `git diff --name-only main -- grpo_workstation_lab` omit the target because the entire lab directory is untracked. The fallback explicitly identified the added probe/backend/tests/manifest and existing external dependencies.

## Findings

| Severity | Verified location | Finding |
| --- | --- | --- |
| P1 | `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py:55` | Review approval is not bound to the reviewed candidate or complete source pins. Execution checks the report path, report hash, decision and run-specific text only. If a source and its mutable manifest pin are updated together, the old report still passes. The source comparison at lines 51–53 confirms agreement with the new manifest, not with the independent review. CPU fault injection accepted a changed backend hash under a report containing only the run text. Require a review-bound candidate/control digest, including all source pins and frozen controls, and verify it before ownership or CUDA. Admission bookkeeping can be excluded consistently from the candidate digest to avoid a circular report hash. |
| P1 | `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py:81` | The pre-CUDA ownership handshake does not attest the original cgroup or effective systemd resource bounds. It requests only MainPID, InvocationID and ActiveState, ignores the recorded launch argv, and accepts lease rows whose CPU/RAM/runtime fields differ from the frozen request. CPU fault injection returned the matching original PID/invocation together with a wrong ControlGroup and infinite runtime/swap, and ownership was accepted. Consequently the script can reach CUDA without demonstrating the cgroup and 300-second/90-second/CPU/RAM/no-swap envelope required for this launch. Compare the complete lease, exact original cgroup/process membership and start identity, launch controls, and effective unit properties before CUDA. Bind the launcher/control source as part of the reviewed package. |

These are reproducible guard omissions, not observations of a live escaping process. No unit was created, queried live, stopped or modified during fault injection.

## Exact source binding

All eight declared source paths were read or inspected for their relevant runtime interaction and independently SHA256-checked against the current manifest. All eight checks matched.

| Source | Observed and manifest SHA256 |
| --- | --- |
| `benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py` | `53c7229daca9ade4c5df874194448938c1edc925abbc71809f9750dd66381e6f` |
| `benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py` | `50a737f63d8c778a5597fa34ac139049af921f44958205e3e1c29fe2bae77254` |
| `grpo_workstation_lab/adapters/gemma_efficient_kernel_probe_v1.py` | `967cc011f3049e1f3bff5d1a9bf357cffeb3b5ad89e40e5be0c3c6313534f7e7` |
| `grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py` | `e71f0a3825be5498ad269e29b99db3d20176676080c50c3fea3e2ca62bcdfc62` |
| `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py` | `48ad0e2ab0b2d8d7effb192d685156ad9c664bddf3551d191144f5feafb5d4bb` |
| `grpo_workstation_lab/reports/gemma_tiled_efficient_training_v1_cpu_candidate.json` | `24c0e73974dd1947d953415ed5a49ae4a611b4b2f75bd69c2b6bb32bf4404330` |
| `grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v1.py` | `c6ddb5ae5a69ba8e4c77fd03247a388b7e9c5c4420708b839fae33d036c552db` |
| `models/gemma-4-31b-it-qat-w4a16-ct/config.json` | `b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2` |

Supplemental review dependencies, not among the manifest's eight pins:

- `grpo_workstation_lab/orchestration/lease_run.py`: `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307`.
- `grpo_workstation_lab/tests/test_gemma_tiled_efficient_training_v1.py`: `f73ffbfea97f44cf744f773999ba554236eebf24ba498b09d46b65353cc1756e`.

The two probes, tiled backend, guard tests and algorithm tests were inspected in full. The imported metric/dispatch helpers, exact installed repeat_kv and installed causal/sliding mask factory paths were inspected. The model configuration was checked as geometry/provenance data; no checkpoint tensors were loaded. The author CPU reports were treated as claims and source records, not as independent verification.

## Independent CPU verification

Executed with CUDA hidden and bytecode writes disabled:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_gemma_tiled_kernel_probe_v1 grpo_workstation_lab.tests.test_gemma_tiled_efficient_training_v1 -v
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py --dry-run
```

Observed: **15 tests passed in 0.480 seconds**, followed by a successful dry run reporting `gpu_load: false` and the exact two cases. The only warning was the pre-existing Hugging Face transfer environment deprecation. No CUDA kernel, model weight loader, optimizer, lease acquisition, Docker action or service launch ran.

The seven probe tests independently verify current source pins, pending-review rejection before ownership, changed digest rejection, frozen case/chunk/seed/request/command/pin-set mutation rejection, actual launcher snapshot contents, original PID/invocation replacement rejection, missing-lease timeout, and sufficient efficient forward/recompute/backward counts with math/flash fallback rejection. Their systemd and operator receipts are mocked.

The eight backend tests perform real CPU arithmetic/autograd: independent FP64 dense-softmax output and Q/K/V gradient references for full head dimension 512 and sliding dimension 256 with offsets/tails, the actual 1024 tile/window boundary at length 1025 with reduced dimension, a real installed 65536-token meta mask path, tiny random two-layer Gemma full forward/backward comparison against installed dense SDPA, real packed-position rejection, and unsupported padding/cache/attention-option rejection. The efficient SDPA call is replaced by CPU math inside a check of the efficient-only dispatch context. These tests establish algorithmic CPU agreement for the tested fixtures, not installed CUDA dispatch or actual QAT policy parity.

Additional fault checks used temporary files and mocked hashes/systemctl output, preserving all real sources/manifests/artifacts. The exact observed results were:

```text
wrong_cgroup_and_unbounded_resource_lease_accepted {'main_pid': 39, 'invocation_id': 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'manifest_sha256': 'source'}
queried_unit_fields ['systemctl', '--user', 'show', 'grpo-lab-gemmatiledkernel1.service', '-p', 'MainPID', '-p', 'InvocationID', '-p', 'ActiveState']
changed_source_and_pin_with_unbound_old_review_accepted True
```

The fault checks are reproducible without CUDA:

```python
# Run from the repository with CUDA_VISIBLE_DEVICES='' and PYTHONDONTWRITEBYTECODE=1.
import copy, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
root = Path.cwd()
sys.path.insert(0, str(root / 'grpo_workstation_lab/adapters'))
import gemma_tiled_kernel_probe_v1 as p
m = json.loads(p.MANIFEST.read_text())
with tempfile.TemporaryDirectory() as tmp:
    fake_root = Path(tmp)
    lab = fake_root / 'grpo_workstation_lab'
    out = lab / 'experiments' / p.RUN_ID
    (lab / 'orchestration').mkdir(parents=True)
    out.mkdir(parents=True)
    fake_manifest = out / 'manifest.json'
    lease = dict(id=p.RUN_ID, unit=p.UNIT, gpu_uuids=p.GPU_UUIDS,
                 ports=[], docker_slots=0, main_pid_at_launch='39',
                 timeout_seconds=9000, cpu_threads=999,
                 host_ram_peak_gib_estimate=999, host_ram_reserve_gib=0)
    (lab / 'orchestration/state.json').write_text(json.dumps({'active_lab_jobs': [lease]}))
    (out / 'launch.json').write_text(json.dumps({
        'stderr': 'invocation ID: ' + 'a' * 32,
        'source_sha256': {str(fake_manifest.relative_to(fake_root)): 'source'},
        'argv': ['systemd-run', '--user', '--unit=' + p.UNIT,
                 '--property=RuntimeMaxSec=infinity', '--property=MemorySwapMax=infinity']}))
    fields = ('MainPID=39\nInvocationID=' + 'a' * 32 +
              '\nActiveState=active\nControlGroup=/wrong-owner.slice\n'
              'RuntimeMaxUSec=infinity\nMemorySwapMax=infinity\n')
    with patch.object(p, 'ROOT', fake_root), patch.object(p, 'LAB', lab), \
         patch.object(p, 'OUT', out), patch.object(p, 'MANIFEST', fake_manifest), \
         patch.object(p.os, 'getpid', return_value=39), \
         patch.dict(p.os.environ, {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': '0,2'}), \
         patch.object(p.subprocess, 'run', return_value=SimpleNamespace(stdout=fields)):
        print(p.owned_lease('source'))  # Accepted instead of raising.
    reports = lab / 'reports'
    reports.mkdir()
    report = reports / 'old_review.md'
    report.write_text('APPROVED_' + p.RUN_ID + '\n')
    changed = copy.deepcopy(m)
    changed['admission'] = 'approved_after_independent_review'
    changed['independent_review'] = dict(decision='approved', artifact_path=str(report),
                                         artifact_sha256=p.sha(report))
    key = 'grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py'
    changed['code_sha256'][key] = '0' * 64
    original_sha = p.sha
    def changed_source_sha(path):
        return '0' * 64 if Path(path) == root / key else original_sha(path)
    with patch.object(p, 'LAB', lab), patch.object(p, 'sha', side_effect=changed_source_sha):
        p.validate(changed, execute=True)  # Accepted despite absent exact review binding.
```

## Prospective numerical and dispatch scope

The bounded candidate would run both cases sequentially on each exact GPU UUID. Existing repository mapping in `configs/action_parity_contract_v2.json` assigns physical GPU0 to the 5090 group and physical GPU2 to the 4090 group. The script verifies the actual CUDA UUID and records name/capability; no live architecture check was made by this reviewer.

| Case | Length | Query/KV heads | Head dimension | Window | Tiles |
| --- | --- | --- | --- | --- | --- |
| full_offset_tail | 1025 | 32/4 | 512 | full causal | 1024 + 1 |
| sliding_offset_unaligned | 1027 | 32/16 | 256 | 1024 | 1024 + 3 |

The model configuration supplies these head geometries and sliding window. Seed `2026093030 + case_index` generates normalized CPU Q/K/V and a shared FP32 upstream derivative, so each architecture receives the same intended values. The reference uses whole-sequence dense boolean causal/window masks, explicit KV repetition, forced math SDPA, scale 1.0, zero dropout, TF32 disabled and reduced BF16 math accumulation disabled. Q/K/V gradients use the same signed upstream scalar product as the candidate. Metric computation rejects nonfinite values before applying fixed output mean/max limits 0.01/0.05 and each gradient mean/max limits 0.05/0.5.

The tiled code preserves global positions for each query tile, uses `[0,end)` KV for full attention and `[max(0,start-window+1),end)` for sliding attention, repeats KV explicitly, and passes the exact causal/window boolean predicate with is_causal=False. The non-reentrant checkpoint receives offsets as immutable positional arguments. Tiled output layout is concatenated as `[batch, sequence, heads, dimension]`.

The CPU dispatcher profiler covers candidate forward and backward only; the math reference is outside it. Two tiles require at least four efficient forward calls and two efficient backward calls per case. The imported guard rejects missing backward, observed math and observed flash fallback. The efficient-only context prevents ordinary fallback; any installed kernel incompatibility or unaligned-mask failure remains an actual GPU gate. No dispatch evidence exists yet.

## Prospective controls and resource limits

The complete frozen manifest request and command were checked. GPU set: physical `[0,2]`, UUIDs `GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4` and `GPU-ef79a5da-b848-4f9d-0757-fef2c475b445`; no ports or Docker slots. CPU request 2 threads. Host RAM estimate 2 GiB plus reserved 32 GiB. Disk free minimum 100 GiB and output estimate 1 GiB. Per-GPU estimate 3 GiB plus reserve 2 GiB. Runtime cap 300 seconds and stop cap 90 seconds. The interpreter is the existing `benchmarks/.venv/bin/python`; environment freezes PCI order, visible GPUs 0,2, OMP/OpenBLAS threads 2, and disables bytecode writes.

Independently evaluating the current launcher systemd_command yields `RuntimeMaxSec=300`, `TimeoutStopSec=90`, `KillMode=control-group`, `Restart=no`, `CPUQuota=200%`, `MemoryMax=36507222016` (34 GiB), and `MemorySwapMax=0`. The normal launcher performs conflict checks, GPU process/headroom checks, CPU/host-RAM admission and disk admission, snapshots entry/direct local imports and manifest, saves the launch invocation, then publishes the lease atomically under a lock. These mechanisms exist, but Finding 2 means the worker does not prove that this bounded control path is the one actually supplying its runtime unit. The launcher source itself is not in the candidate's eight pins.

The worker waits up to ten seconds for the own lease and rejects changed mapping, multiple own rows, wrong unit/UUID/ports/Docker slot, changed original PID/invocation or manifest snapshot. These checks precede the first torch import and CUDA query. It sets a 2 GiB PyTorch allocator cap per GPU, requires 5 GiB free before each case and 2 GiB free after calculations, and checks the 100 GiB disk floor before tensor export. The 3 GiB request allows an estimated additional 1 GiB beyond the allocator cap; it is not a measured peak.

Fixed raw tensor payload estimates are 249.244 MiB per full case and 161.475 MiB per sliding case, approximately 821.438 MiB across two GPUs before serialization metadata. The 1 GiB quota is an admission estimate, not an enforced filesystem quota. Host/GPU timing and peak memory remain unmeasured.

Receipts and tensor files use exclusive creation; no existing receipt is overwritten. Successful numeric calculations export Q/K/V/upstream/mask/output/reference/all gradients, hash the archive, and save per-case numeric/operator counts before numerical or trace gate rejection. Earlier cases survive a later failure. Nonfinite metrics or an earlier kernel/ownership failure produce the failure receipt, and may not provide a complete raw tensor archive. The terminal result is written only after all four cases pass. The current terminal result explicitly withholds model/policy/optimizer/context qualification.

## Residual gates and required next steps

1. Repair both findings in a newly frozen candidate/control package, preserve this review and the original candidate, and independently review the new exact source/control digests. Add CPU regressions for coordinated source-and-pin drift and wrong cgroup/effective bounds before any CUDA.
2. Obtain fresh parent resource admission after reconciling existing jobs and physical GPU0/2 ownership. Independently verify original unit/PID/invocation/cgroup/start identity and effective bounds before CUDA. No approval or lease is supplied by this report.
3. Only after approval, run one bounded tensor-only job and audit all four actual numerical/operator receipts against the unchanged tolerances; confirm actual efficient forward, checkpoint recomputation and backward on both GPU architectures. Preserve all failure artifacts and do not silently retry.
4. Before releasing the lease, audit the original invocation's terminal state, empty cgroup/processes, no selected-GPU compute holders or ports/Docker resources, and exact state reconciliation. The launcher does not automatically perform terminal cleanup; parent ownership and terminal evidence remain necessary.
5. Independently review the real CUDA terminal result before satisfying downstream prerequisite contracts. The tested CPU fixtures and a future primitive pass do not satisfy exact QAT natural-policy 0.02 mean/0.10 max nat parity, natural full-model/all-six-rank backward or actual 32768/65536 memory and runtime.
6. Real K=6 binary-reward preparation/update/export/sync/resume, held-out evaluation, compaction correctness, and 32768 input plus 32768 generated output serving/training remain separate open qualification gates.

No implementation, manifest, existing artifact, registry, service, GPU lease or external message was changed by this reviewer. This report was created exclusively and made read-only.
