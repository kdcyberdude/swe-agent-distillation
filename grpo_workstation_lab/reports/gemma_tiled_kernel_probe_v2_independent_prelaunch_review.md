# GEMMATILEDKERNEL2 independent prelaunch review

Decision: **approved for one bounded tensor-only attempt under the frozen controls**. Bugbot found no remaining launch-blocking bug in this exact candidate. Fresh parent resource admission and successful actual runtime ownership checks are still required. This review grants no GPU lease or launch authority and establishes no actual CUDA, policy, model backward, training, optimizer or target-context qualification.

Approval marker: **APPROVED_GEMMATILEDKERNEL2**.
Observed UTC: 2026-10-01T03:30:46.173685+00:00.
Repository: `/home/kd/Desktop/proj/gemma_swe`.
Review mode: natural language fallback, because the added lab package is untracked and the independently recomputed `git diff --name-only main...HEAD -- grpo_workstation_lab` and `git diff --name-only main -- grpo_workstation_lab` omit it.

Candidate: `grpo_workstation_lab/experiments/GEMMATILEDKERNEL2/candidate_manifest.json`.
Candidate and pending working manifest SHA256: `9f93326afd7b1d313d17451f738395893b1931cb52383532feb390a9dce65834`.
Control SHA256: `14cd6f061ba233c8d5d4ccd1839fccdb58a6b8cf3d8c8706fa6f4b59d10ed5cf`.
Machine admission artifact: `grpo_workstation_lab/reports/gemma_tiled_kernel_probe_v2_independent_prelaunch_review.json`.

## Scope and findings

No actionable correctness bug remains in the reviewed v2 launch package. Approval covers the unchanged primitive BF16 Q/K/V tensor arithmetic, numerical gates, efficient dispatcher proof and per-tile checkpoint recomputation, across the two frozen cases on each of physical GPU0 and GPU2. It covers at most one fresh admission/attempt, within 300 seconds plus a 90-second stop cap. It does not permit silently retrying a failed or uncertain attempt.

The v1 blockers were independently reproduced in the prior immutable review `reports/gemma_tiled_kernel_probe_v1_independent_prelaunch_review.md`, SHA256 `eeabf64dca4a1696217ceee5f8c16a13fa120a751ba569e56b62998da97e250d`. That review remains unchanged and blocked. V1 manifest remains SHA256 `b2858dd810f8f42198c8e00f3e4bca8255a7b5d68b98f4699fc24aa800aae16c`. V2 is a separate candidate, not a retroactive approval of v1.

The new worker, parent launcher and tests were read in full. The twelve current source pins were independently checked. The pinned prior arithmetic/backend/guard code and relevant installed mask/repeat-KV paths were reviewed in the same independent session. The prior fifteen CPU guard/algorithm/integration tests passed independently in 0.480 seconds; their source bytes are unchanged. Author test summaries were not accepted in place of new checks.

## Complete source pins

All twelve observed hashes match the frozen candidate map:

| Source | SHA256 |
| --- | --- |
| `benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py` | `53c7229daca9ade4c5df874194448938c1edc925abbc71809f9750dd66381e6f` |
| `benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py` | `50a737f63d8c778a5597fa34ac139049af921f44958205e3e1c29fe2bae77254` |
| `grpo_workstation_lab/adapters/gemma_efficient_kernel_probe_v1.py` | `967cc011f3049e1f3bff5d1a9bf357cffeb3b5ad89e40e5be0c3c6313534f7e7` |
| `grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py` | `e71f0a3825be5498ad269e29b99db3d20176676080c50c3fea3e2ca62bcdfc62` |
| `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py` | `48ad0e2ab0b2d8d7effb192d685156ad9c664bddf3551d191144f5feafb5d4bb` |
| `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v2.py` | `8e0395672c29a13ea080ee5a2571df2a450132845d86001d739673e9bad0d8b3` |
| `grpo_workstation_lab/orchestration/gemma_tiled_kernel_launch_v2.py` | `01961c7a4a23b75a6c8745f34c08ff7dfc0c3dcab8c14ee96f6ee6c0bd7fc72d` |
| `grpo_workstation_lab/orchestration/lease_run.py` | `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307` |
| `grpo_workstation_lab/reports/gemma_tiled_efficient_training_v1_cpu_candidate.json` | `24c0e73974dd1947d953415ed5a49ae4a611b4b2f75bd69c2b6bb32bf4404330` |
| `grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v1.py` | `c6ddb5ae5a69ba8e4c77fd03247a388b7e9c5c4420708b839fae33d036c552db` |
| `grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v2.py` | `72813ec4ed536a4d31fe7906852cdf56dbcd7e5d36158f8c3b2ffaa53b9cd2b2` |
| `models/gemma-4-31b-it-qat-w4a16-ct/config.json` | `b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2` |

The supplemental unchanged CPU algorithm test `grpo_workstation_lab/tests/test_gemma_tiled_efficient_training_v1.py` remains SHA256 `f73ffbfea97f44cf744f773999ba554236eebf24ba498b09d46b65353cc1756e` and is not a runtime source imported by the probe.

## Independent verification and preserved failure history

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_gemma_tiled_kernel_probe_v2 -v
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v2.py --dry-run
```

Observed: all **six v2 tests passed in 0.057 seconds**. The dry run reported `gpu_load: false` and exactly the frozen control digest. The six tests cover a positive approved ownership fixture, pending admission rejection, coordinated backend-source/manifest-pin drift under an old review, all effective unit bound replacements, complete lease and launch-command replacements, process start/membership replacements and kernel cgroup bound violations. Systemd, process, cgroup and source fixtures are synthetic; no real CUDA or systemd unit was used.

Fifteen additional independent CPU checks exercised gaps beyond the author suite, using temporary copies of the sources and actual validator/ownership/parent-publication functions. Their results were:

```text
attestation_decision REJECTED Independent review does not bind the exact candidate and complete source map
attestation_approval_marker REJECTED Independent review does not bind the exact candidate and complete source map
attestation_run_id REJECTED Independent review does not bind the exact candidate and complete source map
attestation_candidate_manifest_sha256 REJECTED Independent review does not bind the exact candidate and complete source map
attestation_control_sha256 REJECTED Independent review does not bind the exact candidate and complete source map
attestation_code_sha256 REJECTED Independent review does not bind the exact candidate and complete source map
launch_returncode REJECTED Original bounded launcher snapshot differs
launch_source_sha256 REJECTED Original bounded launcher snapshot differs
parent_control_drift REJECTED Parent admission source/control differs
parent_archive_drift REJECTED Complete parent source snapshot differs
actual_process_start_ticks_drift REJECTED Parent original process start identity differs
actual_process_command_drift REJECTED Main process command differs
missing_parent_identity_timeout REJECTED Own original identity/lease did not arrive within ten seconds
actual_parent_publish_and_worker_handshake PASSED 123
repeat_parent_admission_preserved REJECTED A prior admission/attempt exists; adjudicate it first
independent_additional_checks 15
```

Method: construct an isolated temporary approved fixture, mutate each review field and update its linked artifact hash, invoke validate(execute=True), restore the fixture, then mutate launcher/parent/process/archive receipts one at a time and invoke owned_lease. Missing identity uses a controlled monotonic clock to verify the ten-second rejection. For the positive parent transaction, import the actual pinned v2 parent module, remove the synthetic prior transaction files, run its real source-copy/admission/atomic-publish code with host/disk checks and lease_run.launch replaced by deterministic CPU stubs, and invoke the actual worker ownership function on the published result. Calling that parent again rejected the prior admission without a second mocked launch. The actual filesystem source archive and atomic hard-link publication were exercised; GPU/lease/systemd effects were mocked.

The unchanged numerical function binding was also directly verified: v2.run.__code__ is v1.run.__code__, with validate and owned_lease bound to the v2 functions and MANIFEST/OUT bound to GEMMATILEDKERNEL2; v2.save.__code__ is v1.save.__code__. This rules out accidental use of v1 admission globals in the actual run function. All real files and manifests were left untouched by these CPU checks.

The initial author run failed three tests with a TypeError caused by cloning v1.validate without its default argument and invoking the clone with only manifest. `experiments/GEMMATILEDKERNEL2/cpu_admission_checks_v1_command_result.json` preserves the raw failure. A `git diff --no-index` of the archived first worker against the current worker verifies the sole repair was `(manifest)` to `(manifest, False)` at line 67. The first candidate/manifests/source archive remain preserved; `cpu_admission_checks_v2_command_result.json` records the three affected tests subsequently passing. This reviewer reran all six tests against the final candidate.

## Repaired review binding

At worker lines 45–48 the control digest hashes the complete manifest payload, excluding only status, admission, independent_review and the digest field itself. It therefore binds all twelve source pins, exact command/resources/cases/tolerances/seed/Torch revision and ownership contract. At lines 62–84 the worker first validates the frozen constants and live source pins, then requires the linked immutable JSON artifact hash, decision, exact run marker, exact candidate-manifest file SHA256, candidate/control equivalence and full source-map equality. Updating a source and its manifest pin together no longer reuses an old review. Changing admission bookkeeping alone does not invalidate the approved control digest.

The parent invokes the same strict execute validator before creating any runtime admission or archive. The preserved candidate is read-only and remains the exact independently reviewed candidate file. The approval JSON binds its actual file SHA256 and complete current twelve-source map.

## Repaired original identity and resource handshake

The parent rejects any pre-existing admission, source snapshot, identity, launch, start/result/failure receipt or unit log. It requires 66 GiB MemAvailable and 101 GiB disk free, archives every pinned source, checks archived digests, publishes a create-only read-only admission, then invokes the pinned original launcher. That launcher repeats conflict/process/GPU/CPU/RAM/port/disk admission under the existing lock, snapshots manifest/entry/direct imports and publishes the lease. The parent captures the returned original invocation/PID/cgroup/start identity and atomically publishes it using an exclusive hard link. Every prior attempt remains preserved.

Before its first torch import or CUDA query the worker waits at most ten seconds for the own lease and original parent identity. It checks the complete bounded lease fields; original service name/MainPID/InvocationID; expected user app.slice cgroup; actual /proc cgroup, command and start ticks; exact original launcher argv, return code and manifest snapshot; original parent PID/start/invocation/cgroup/control fields; parent manifest/control/full-source admission; live and archived hashes for all twelve sources; effective systemd CPU/RAM/swap/runtime/stop/KillMode/Restart/NRestarts fields; and actual cgroup cpu.max, memory.max, memory.swap.max and zero current swap.

Frozen effective unit properties are CPUQuotaPerSecUSec=2s, MemoryMax=36507222016 (34 GiB), MemorySwapMax=0, RuntimeMaxUSec=5min, TimeoutStopUSec=1min 30s, KillMode=control-group, Restart=no, NRestarts=0. Kernel CPU quota must be exactly two times its period; memory.max must be 34 GiB; swap.max and swap.current must both be zero. A parent publication failure leaves the worker closed before CUDA, subject to the frozen unit timeout and required terminal audit.

These checks repair both v1 blockers. Actual systemd property formatting, process membership and kernel cgroup values remain live runtime gates; CPU fixtures do not establish that this host will satisfy them.

## Bounded tensor cases and numerical/trace gates

Physical GPU0 UUID `GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4` belongs to the repository's 5090 group and physical GPU2 UUID `GPU-ef79a5da-b848-4f9d-0757-fef2c475b445` to its 4090 group (`configs/action_parity_contract_v2.json`). The actual probe checks UUID and records device name/capability. No live GPU query was made during review.

| Case on each GPU | Length | Query/KV heads | Dimension | Window | Tiles |
| --- | --- | --- | --- | --- | --- |
| full_offset_tail | 1025 | 32/4 | 512 | full causal | 1024 + 1 |
| sliding_offset_unaligned | 1027 | 32/16 | 256 | 1024 | 1024 + 3 |

Identical CPU seeds generate normalized BF16 Q/K/V and FP32 upstream values for each architecture. Whole-sequence forced math SDPA with explicit KV repetition and the exact dense causal/window mask supplies output and Q/K/V gradient references. Scale 1.0, zero dropout, disabled TF32 and disabled reduced BF16 math accumulation are frozen. All values must be finite. Output mean/max absolute differences must be at most 0.01/0.05; each Q/K/V gradient mean/max at most 0.05/0.5. These are tensor units, not the downstream policy nat thresholds.

The tiled backend preserves global causal/window indices, crops only invisible KV, repeats KV explicitly and recomputes each tile using non-reentrant checkpoint. The candidate-only dispatcher profile covers actual CUDA forward/backward, excluding the math reference. Each two-tile case requires at least four efficient forward calls and two efficient backward calls; math/flash fallback or missing recomputation/backward fails. Installed kernel support, unaligned mask handling, actual numeric agreement and actual efficient dispatcher receipts remain unmeasured CUDA gates.

## Resource and artifact envelope

GPU request: physical GPUs [0,2], exact UUIDs above; no ports or Docker slots. CPU request 2 threads. Host RAM estimate 2 GiB plus reserve 32 GiB; frozen MemoryMax is 34 GiB with no swap. Disk minimum 100 GiB plus 1 GiB output estimate. Per-GPU estimated peak 3 GiB plus required 2 GiB reserve. PyTorch allocator cap 2 GiB per selected GPU; at least 5 GiB free before each case and 2 GiB free after calculations. RuntimeMaxSec=300, TimeoutStopSec=90, Restart=no and KillMode=control-group. The command uses the existing benchmark interpreter, PCI_BUS_ID order, CUDA_VISIBLE_DEVICES=0,2, OMP/OpenBLAS threads 2 and disabled bytecode writes.

Raw fixed tensor payload estimates are 249.244 MiB per full case and 161.475 MiB per sliding case, about 821.438 MiB across both GPUs before serialization metadata. The 1 GiB output quota is an admission estimate, not an enforced filesystem quota. GPU allocation statistics, wall time and actual host memory are not measured yet.

Receipt/tensor writes are exclusive and preserve earlier cases. Completed numeric calculations export Q/K/V/upstream/dense mask/output/reference/all gradients and hashed per-case archives, then save numeric/operator rows before rejecting a numerical or trace failure. Earlier exceptions or nonfinite metrics may provide only failure and partial prior receipts. The final result is written only after all four cases pass and explicitly withholds policy and target-context qualification. Source snapshots and parent transaction receipts are read-only/create-only. Terminal lease reconciliation is performed by the parent, not automatically by the launcher.

## Required residual gates

1. Parent must obtain fresh exclusive resource admission for the exact GPUs and inspect existing jobs before executing the approved parent launcher. This review supplies no lease and does not launch a GPU job.
2. Preserve the frozen candidate file and all twelve pins; promotion may update only admission/status/linked review bookkeeping while retaining the approved control digest. Run the v2 parent launcher so the complete archived-source and original-runtime handshake is supplied.
3. Run at most one bounded tensor-only attempt; retain any failed/uncertain result. Require all four actual CUDA numerical, efficient forward/recomputation/backward and UUID/architecture receipts before calling the primitive passed.
4. Independently audit the terminal original invocation, absence of surviving original cgroup processes and selected-GPU compute holders, and exact lease/state reconciliation. Preserve unit logs, launch/admission/identity/source snapshots, raw tensors and failures. A parent/worker failure does not authorize automatic reuse of the attempt directory.
5. Obtain a separate independent CUDA terminal review before using the result as a downstream prerequisite. This CPU approval does not qualify exact QAT policy parity; the original 0.02 mean/0.10 max nat gate remains unchanged.
6. Real full-model natural-context/all-six-rank backward, actual 32768/65536 memory/runtime, genuine K=6 binary-reward update/export/sync/resume, held-out performance, compaction and 32768 input plus 32768 generated output remain open separate gates.

No implementation, manifest, existing review/artifact, registry, lease, service, GPU or external recipient was modified by this reviewer. Only the two newly requested immutable review artifacts were created.
