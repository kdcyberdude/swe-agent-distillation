# VLLM30V2NATURAL2 independent prelaunch review

**Verdict: scoped CPU PASS for one bounded, zero-adapter natural-token diagnostic, contingent on fresh parent resource/lease admission.** This review did not start a GPU, Docker container, or systemd unit. Live resident quantization, selected tensor equality on all PP ranks, and the worker/native/HTTP token join remain unverified outcomes of the proposed run. This is not a GRPO, SRE episode, compaction, nonzero-LoRA, or 32,768-input plus 32,768-output qualification.

## Frozen source and control evidence

At review, the private `experiments/VLLM30V2NATURAL2/` root was mode 0700, its manifest/plans/logs were owner-mode 0600, and `/tmp/grpo-v2n2-u1000` was absent. No NATURAL2 live receipts existed. SHA-256 values independently recomputed with `sha256sum`:

| File under `grpo_workstation_lab/` | SHA-256 |
|---|---|
| `adapters/vllm30_v2_resident_identity_v2.py` | `1a8561873e87b72bdcfe42f840c893df85ce63a0b44852a2c797d553d1c8926f` |
| `adapters/vllm30_v2_resident_hook_v3.py` | `fecd2f9ce540b53756b46541c1445924b6cbf99262aa648cdb48949b7afb90b5` |
| `adapters/vllm30_v2_activation_v3.py` | `4ed9e3006eee9727d0843869c186c5451ef2aa9daa339ee4d5dffff63541c682` |
| `adapters/vllm30_v2_capture_staged_v3/vllm/v1/worker/gpu/model_runner.py` | `48fd38cd2b1328bd1fd196f1db4c36bd8434886e768d6428e755f1086bc2196c` |
| `adapters/vllm30_v2_natural2_resident_launcher_v1.py` | `262534c4a9dbc4c43df626427af82144f7d5e839a06cd5b41e152c3d24372f64` |
| `adapters/vllm30_v2_natural2_live_witness_v1.py` | `6c371999860844e12528e725fb7ccae5788a2f38088c8e669f836b2de1aea0ee` |
| `adapters/vllm30_v2_natural2_actor_admission_v1.py` | `53af41d7b1635a2cd64e732a070a7fb1903a8a833dd8ecc4213e3ccff4832a8b` |
| `adapters/vllm30_v2_natural2_actor_v1.py` | `e1412d7828065a50ea1214b30e6b389bfc6666925fb61842d7d004e914918466` |
| `orchestration/vllm30_v2_natural2_promotion_v1.py` | `6abc6cad0f4dba1509165091dbfa212f2c6e20621f884daef91f3098b6713c96` |
| `orchestration/vllm30_v2_natural2_monitor_v1.py` | `252244067acd8a0668148eb3b89f9a5694deb97b464dc80f6c0837d364e4a369` |
| `experiments/VLLM30V2NATURAL2/manifest.json` | `166219cd53af9fd07df739aa1d7cef28f746d388c8567aa9e23c3f8fb208600f` |
| `experiments/VLLM30V2NATURAL2/actor_control_plan.json` | `556fa42f6b27c39125007edf69f04d3d9b1e07601e5671bf7b6e5ea67349377f` |
| `experiments/VLLM30V2NATURAL2/live_gates_plan.json` | `45ed7a85863534dab2578b228ababfbbaa8e4be6a5b9baf9bdba2383e7d07733` |
| `experiments/VLLM30V2NATURAL2/external_controls_plan.json` | `3c464b7f346faefc799c13dd04f32ff9bb668240aa4f1c0242ffc6ea6c423212` |
| `experiments/VLLM30V2NATURAL2/model_full_hash_preflight.json` | `ddc360869adfab1a5fb06189bbf572dcf89a7de63cacb88eaf409e4b04558115` |

The current external controls bind the monitor, promotion helper, live-gates plan, manifest, lease and telemetry sources. The actor plan binds actor source and 360-second unit command; witness and admission pin that exact actor-plan hash. The launcher independently checks its source map, local model/tokenizer/config, recorded full model hash preflight stat identity, vLLM installation, and staged V3 overlay. It uses PP3 on physical GPUs 0/1/5, rank-32 *serving capacity* with no loaded adapter, configured max model length 65,536, and a short private `TMPDIR`/`VLLM_RPC_BASE_PATH`. The proposed request is one natural token from archived task #5 (`fastapi_14301`), not a long-context stress call.

The installed vLLM 0.30 source defines `Gemma4ForConditionalGeneration` with `language_model: Gemma4ForCausalLM` and nested `model: Gemma4Model`; the repaired guard checks these individually. It retains separate compressed-tensors W4A16/Marlin, PP partition, selected source/resident tensor bytes and frozen-base/zero-adapter checks. A failed guard writes a per-rank, create-only failure receipt and raises. The selected bytes are partial evidence; the implementation explicitly records that full resident-weight equivalence is not proven.

## Same-service actor gate

**Conditional PASS.** This branch is frozen before launch under the one 900-second server lease. The monitor owns the create-only pre-attestation and resident promotion. It stops the exact bound unit on any guard-failure receipt or absent all-three promotion after 300 seconds. Promotion binds the same invocation, main PID/start, each rank's selected GPU UUID, worker PID/start and resident receipt hash; later ticks revalidate it. The parent must not race those monitor-owned writers.

Only after promotion may the parent run the exact fresh actor-admission command. Admission rechecks all PP processes, listener ownership, `/health`, served model alias/root, cgroup swap/OOM, host pressure, selected GPU free reserve, and server elapsed time at most 500 seconds. The actor process checks its own unit/cgroup and the same live server invocation/main PID/start with elapsed at most 500 seconds *before* HTTP, then writes a create-only `actor_start.json`. The monitor stops if actor admission is absent after 500 seconds, actor start is absent after 30 seconds or by 500 seconds, or the actor unit ends without a joined receipt. The actor unit has a 360-second cap; the monitor and server caps are 895 and 900 seconds, respectively. This leaves at least 35 seconds between an on-time actor cap and monitor cap. The parent must exact-stop/reconcile after success or failure and must not start another actor under this experiment ID.

The monitor returns when `natural_join.json` exists, leaving the parent's exact stop and the server's 900-second systemd cap as completion controls. This is a bounded operational dependency, not evidence of a successful token or request join.

## Reproduction of CPU review

From `/home/kd/Desktop/proj/gemma_swe`:

```sh
python3 -m pytest -q grpo_workstation_lab/tests/test_vllm30_v2_resident_identity_v2.py grpo_workstation_lab/tests/test_vllm30_v2_resident_hook_v3.py grpo_workstation_lab/tests/test_vllm30_v2_natural2_promotion_v1.py grpo_workstation_lab/tests/test_vllm30_v2_natural2_contract_v1.py
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural2_resident_launcher_v1.py --dry-run
```

Observed: **30 tests passed in 0.97 seconds** and launcher dry-run passed. The tests cover wrapper/quant/tensor failures, all-rank promotion/300-second cutoff, actor start identity/500-second cutoff, actor-terminal stop, and current plan/source SHA closure. A separate six-second isolated venv subprocess with V3 `sitecustomize` opt-in imported both staged worker and output-processor modules from their pinned lab paths and emitted three activation/import receipts; it did not load a model or GPU. The active venv does not contain pytest, so the focused pytest command uses host `python3`.

## Required live decision

The parent may admit **one** bounded NATURAL2 diagnostic only after fresh lease/process/port/disk reconciliation and exact-source verification against the hashes above. Preserve a failure as the result; use a new experiment ID for any later repair. Promotion to a training experiment still requires a real all-PP resident pass, exact one-token worker/native/HTTP raw-score join, clean cleanup, nonzero-adapter parity, a real six-attempt verifier-binary reward group, update/resume/evaluation, compaction, and the 32,768-input plus 32,768-output case.
