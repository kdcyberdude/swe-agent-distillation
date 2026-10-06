# QATSERVICEV1 independent CPU prelaunch review

**Verdict: BLOCKED for live launch.** The frozen service cannot start the pinned V2 overlay with its declared environment. This review launched no GPU/model service, Docker container, task, or systemd support unit. The separate OpenScience v5 adapter's earlier CPU PASS remains conditional on a working, independently admitted QAT service.

## Reproduced launch blocker

`adapters/qatservicev1_launcher.py` enables `GRPO_LAB_V2_RESIDENT_ENABLE=1`, selects the V2 activation site through `PYTHONPATH`, and intentionally omits `GRPO_LAB_CAPTURE_DIR` from `launch_env()` (lines 132–157). The candidate report says this omission disables strict token capture for OpenScience's temperature-0 evaluation requests. But pinned `adapters/vllm30_v2_activation_v5.py:150–154` requires a nonempty capture directory whenever that overlay activates. `adapters/vllm30_v2_activation_site_v5/sitecustomize.py:5–13` then exits 86 on the resulting exception, before vLLM loads weights or opens port 8023.

The exact CPU-only reproduction, with CUDA hidden, exited 86 and printed `V2 resident activation failed: RuntimeError: V2 import, capture, and resident directories are required`:

```text
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/vllm30_v2_activation_site_v5:/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters GRPO_LAB_V2_RESIDENT_ENABLE=1 GRPO_LAB_V2_IMPORT_DIR=/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/QATSERVICEV1/imports GRPO_LAB_V2_RESIDENT_DIR=/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/QATSERVICEV1/resident benchmarks/.venv/bin/python -c 'print("unexpected success")'
```

The five supplied CUDA-hidden unit tests and all four candidate dry-runs pass, but none executes the declared `sitecustomize` activation with the exact service environment. A versioned repair should preserve the pinned import and resident witness while explicitly permitting capture-disabled evaluation calls, and test both that positive route and a missing/invalid resident or import directory negative. Merely setting `GRPO_LAB_CAPTURE_DIR` would activate the strict tap again and leave the OpenScience temperature-0 compatibility issue unresolved. Do not alter the primary GRPO behavior-probability capture path to accommodate this evaluation service.

## Other admission requirements

- The selected-resident witness, exact checkpoint inode/size/mtime preflight, three worker UUIDs, live cgroup/listener checks, 7,200-second service cap, 90-second stop cap, and separate one-Docker-slot v5 dependency are present in source and manifests. They remain unexercised in this service. The saved full hash preflight is a prior digest with current file-identity check, not a fresh full rehash or proof of every resident weight.
- The candidate report explicitly leaves parent support-unit launch ownership to a future reviewed helper or equivalent exact invocation receipts. Before any live start, the parent must make timeout-after-unit-creation races fail closed for promotion and telemetry support launches, including exact-owned cleanup or an unresolved marker. Neither supplied five tests nor the frozen candidate provides that parent support-launch proof.
- A successful service load and selected tensor attestation would admit only the narrow OpenScience transport smoke. It would not qualify a natural GRPO token with behavior log probability, an update, or the 32,768-input plus 32,768-output case.

## Frozen bytes and checks

The reviewed candidate hashes match `reports/qatservicev1_cpu_candidate.md`: launcher `5b3637a442741c4162baff05c00adcc1b78c44cf1e58dc46c9a123e46d2236bf`, TMP helper `29d39705d3e22776ad25d3c61156bd5475f81413fe088f38ca4619b27736572a`, attestor `78855cdefe3bc761f8a5326beff8abe99c9ca060e91c9712c3e15f3719aeeeae`, promotion monitor `c9d855c110186d9013aaa785288ec5288931c7d12d797b24e3f56872677b8029`, telemetry wrapper `d92f2b68e85712f13e60940b8588bd22211af89dede5dcfa9f4554957f20cc5a`, five-test file `f199816529f9482dd4e42c528037075eb2809715ec482507f9d9fcd9221fe1ff`, service manifest `0163bfdc99d0fe4cbb711ed42f406eda2c47e43a91520fb366c27b2725d1d77a`, full-hash preflight receipt `cedf102a42a59e63d73fbe9db6075ccc1173218acb825078f7cb62ebefc7f843`. Frozen v5 OpenScience adapter/helper/lease hashes also match its independent report (`cb7a7eff...`, `0b421e7e...`, `fcf2f2d1...`).

Executed `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qatservicev1_cpu -v`: 5/5 PASS. `--dry-run` for the launcher, attestor, promotion monitor, and telemetry wrapper each returned zero. These checks do not override the reproduced exit 86.
