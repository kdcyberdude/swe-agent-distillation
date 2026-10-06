# Exact-token QAT policy parity diagnostic

Implemented CPU-side 2026-09-28 in `adapters/qat_policy_parity.py`; **no GPU,
Docker, or service command was run for this work**. The comparison route is
diagnostic and always reports `qualified_for_optimizer=false` until the
archived server's loaded-byte identity and selected-logprob semantics are
independently attested.

## Evidence and selection

`reports/q0l2_review.md` and `experiments/Q0L2/results.json` establish a
six-rank **load-only** pass: the QAT-effective-weight FSDP model mapped to
buses `01,02,21,C1,C2,E1`, with 410 packed and 423 plain source mappings,
rank-32/alpha-64 q/v LoRA, tied head, and representative source/loaded
fingerprints. Load took about 340 seconds; the highest reported CUDA reserved
peak was 14.527 GiB. They do not establish a full forward or policy parity.
`experiments/Q0B/manifest.json` proposes an eight-token backward probe; its
outcome is separate from this archived-trajectory comparison.

The first parity screen chooses **the first original agent call from each of
the six R0SMOKE attempts**, one per FSDP rank. Exact full sequences have
1,481–1,520 tokens and 149–188 selected action tokens, respectively. No
pre-action prompt is shortened and **every** selected action token is compared.
The route refuses a first call above 2,048 total tokens or 256 selected
tokens. Later calls, compaction boundaries, and nonzero adapters need distinct
staged screens; the first screen is not evidence for them. These lengths came
from the saved `experiments/R0SMOKE/group/prepared_rollouts.json` and are
asserted in the CPU test.

`load_archive` checks the adjacent preparation proof and output digest, at
least six hashed copies of result/call/request/server files, original group,
re-adjudication, split/task/source files, every listed source hash, six common
QAT source/policy records, complete action masks, and exact optional adapter
rank/alpha/base/checkpoint/manifest identity. Rank 0 performs source hashing
once and broadcasts admission failure before any model load. The route then
uses the existing `resum_training.make_policy`, QAT dequantizing FSDP loader,
and `resum_training.selected_logprobs` with `final_logit_softcapping` applied
as `30*tanh(logit/30)` before `log_softmax`. For a nonzero adapter, it loads
only a matching rank-32 export through `resum_training.load_adapter`.

The JSON output includes, for **each selected token**, its position, token
ID, archived vLLM selected log probability, learner raw model log probability,
signed and absolute difference. Each sequence also records selected-token
count, mean/max/p95 absolute discrepancy, signed sequence-logprob difference,
and sum of absolute discrepancies. It never subsamples 32 tokens or silently
uses the permissive updater audit. NaN, missing selected tokens, detached
files, mixed policy, altered sources, and output overwrite fail closed.

## Probability contract and threshold

The learner value is the raw Gemma 4 model probability after final tanh
softcap and full-vocabulary normalization. The archived serving request asked
for temperature 1, top-p 1, top-k 0, so its sampler transform *should* be an
identity if vLLM honored those values. The saved response does not prove
whether its `logprobs.content` field was computed before or after sampling
filters, nor cryptographically attest the QAT bytes loaded across serving
workers. Thus an observed match is a **provisional numerical diagnostic**, not
behavior-policy probability certification.

The provisional, predeclared screen is mean absolute difference ≤0.02 nat per
selected token **and** maximum absolute difference ≤0.10 nat for **each** of
the six sequences. These are intentionally tighter than the existing updater's
0.1/0.5-nat sparse screen. BF16 head matmul and W4A16 serving versus
dequantized BF16 learner can accumulate low-bit rounding differences, while a
single context/softcap mismatch should produce an outlier; these cutoffs are
engineering hypotheses, **not calibrated acceptance tolerances**. A trusted
small-input full-logit reference, exact serving-process identity, and
independent BF16/quantized numerical spread must set final thresholds before
an optimizer can use behavior ratios. The route always emits
`qualified_for_optimizer=false` regardless of provisional pass.

## Commands and proposed lease

CPU inspection, which authenticates archived hashes and prints the bounded
selection, can be run without a GPU:

```bash
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_policy_parity.py inspect \
  --rollouts grpo_workstation_lab/experiments/R0SMOKE/group/prepared_rollouts.json \
  --provenance grpo_workstation_lab/experiments/R0SMOKE/group/prepared_rollouts_provenance.json \
  --policy-version base
```

**Proposed only; parent authorization and a fresh six-UUID lease required:**

```bash
timeout 30m env QAT_LAB_GPU_LEASE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  benchmarks/.venv/bin/torchrun --standalone --nproc-per-node=6 --max-restarts=0 \
  grpo_workstation_lab/adapters/qat_policy_parity.py compare \
  --rollouts grpo_workstation_lab/experiments/R0SMOKE/group/prepared_rollouts.json \
  --provenance grpo_workstation_lab/experiments/R0SMOKE/group/prepared_rollouts_provenance.json \
  --policy-version base \
  --output grpo_workstation_lab/experiments/<new-parity-id>/parity.json
```

Proposed resource request: physical GPUs 0–5 with UUIDs recorded in
`inventory/hardware.json` (GPU 6 excluded), 21 GiB peak plus 2 GiB reserve
per GPU as a **planning estimate**, 16 CPU threads, 120 GiB host RAM plus
40 GiB reserve, 100 GiB disk free, under 100 MiB new output, zero Docker
slots and ports, PCIe FSDP traffic, 30-minute process-group wall cap, and
new experiment directory. Q0L2's load-only peaks support starting this gate
but do not prove 1,500-token forward memory; Q0B's shorter forward/backward
should pass first. Parent must reconcile current jobs, UUID lease, memory and
host headroom immediately before launch, capture the exit code, and preserve
six rank records and failure logs.

## CPU verification

```text
benchmarks/.venv/bin/python grpo_workstation_lab/tests/test_qat_policy_parity.py
Ran 5 tests — OK
benchmarks/.venv/bin/python -m py_compile grpo_workstation_lab/adapters/qat_policy_parity.py
exit 0
```

Tests cover exact full first-call selection, per-token and sequence
differences, missing/nonfinite-token rejection, and detached/incomplete source
provenance refusal, and the no-grad selected-token softcap path on a tiny CPU
head. No full-model forward or FSDP collective was exercised.

## Q0P runner-source drift and diagnostic retry gate

`experiments/Q0P/unit.log` shows Q0P stopped before model weight loading:
rank 0 rejected `benchmarks/run_one.py` because its current SHA256 differs
from the SHA256 bound when R0SMOKE was collected. This is expected after the
later default-off exact-context runner edit. It does **not** authorize changed
rollout bytes or different grader/model/server/task sources.

The CLI now has an explicit `--allow-runner-code-drift` flag. With that flag,
only the exact `benchmarks/run_one.py` source path may differ. The checker
still hashes and authenticates every other source in the preparation proof,
including the original group, six results/calls/requests/server configs,
snapshot, split, task files, model safetensors, and converter. It records both
runner hashes in inspection and parity output. The default remains strict;
every parity output still sets `qualified_for_optimizer=false`, including
one that passes the provisional numerical screen.

CPU preflight command **run successfully** before any GPU retry:

```bash
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_policy_parity.py inspect \
  --rollouts grpo_workstation_lab/experiments/R0SMOKE/group/prepared_rollouts.json \
  --provenance grpo_workstation_lab/experiments/R0SMOKE/group/prepared_rollouts_provenance.json \
  --policy-version base --allow-runner-code-drift
```

It admitted six exact first-call cases and reported only the runner drift:
archived `14165339968105e89597dd56e21f7d5b7af586ddcf0a4dace01d528091295d8f`,
current `83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863`.
It retained `learner_compatible=false` and
`archived_server_identity_attested=false`. The same command **without** the
flag was run and rejected the changed runner with exit 1. CPU tests now run
five cases: strict rejection, single-runner exception with both hashes, and
second-source-drift refusal are included. No GPU or Docker retry was run by
this implementation work.

For a parent-authorized retry, add `--allow-runner-code-drift` to the proposed
`compare` command above. This is a diagnostic exception only; a fresh
collection under the current runner and full server/probability attestation
remain necessary before an optimizer update.
