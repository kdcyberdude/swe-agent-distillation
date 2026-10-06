# QAT base-policy K=6 rollout adapter

## Implemented

`adapters/group_rollout.py` is a sequential controller over `benchmarks/run_one.py`; it does not import verifier patches or expose the actor to host tools. It permits only the `mini-swe-agent` Docker harness, the QAT base model, and a loopback vLLM endpoint. It selects a task from `configs/evaluation_contract.json`'s **train** partition and records its canonical task number. Each of six initial attempts gets a unique seed, output directory, fresh runner-extracted snapshot, and new Docker workspace. The runner performs hidden-test verification in a separate fresh workspace.

The controller never selects a successful seed or regenerates a failed attempt. Retry limit is zero. It writes `group.json` before launch and after every attempt, with UTC timestamps, commands, statuses, rewards, snapshot and server configuration digests, and per-attempt result paths. It returns nonzero if any attempt is invalid. Existing group directories are refused, preserving prior evidence. Each runner subprocess receives `GRPO_LAB_BOUNDED_DOCKER=1`; `run_one.py` uses this opt-in for CPU/PID/single-file Docker limits and per-request `top_k=0`. A 1,200-second whole-episode default timeout terminates the runner process group and records `timeout`. The controller makes no retry.

Admission checks include six complete runner outcomes; same base policy revision, snapshot HEAD, grader version/image, and server configuration; exact agent-call counts and segment IDs; prompt and completion token IDs; captured `top_k=0` for every agent call; selected-token logprobs matched to the saved server response; and independent 32,768 input / 32,768 output ceilings within a 65,536 total context. The snapshot archive and split are hashed. Tool output and summary calls are absent from `training_calls.jsonl`; their context records remain in the runner artifacts. The controller reports `verification.resolved` as **grader resolved**, not safe remediation.

Snapshot HEAD is resolved from `.git/HEAD` and its ref inside the canonical archive. It is separate provenance from the task manifest's `base_commit`: for #104 `rich_3067`, the prepared archive HEAD is `fbef5921fbabe35504c24c79a0e2206dadeb0bf8` while the manifest base commit is `1ad6f73a4d1d3b40ac3f879feccfaad66412bd1d`. The original controller incorrectly required them to be equal, marking all six R0SMOKE attempts invalid after real runner completion. `--readjudicate --group-dir ...` rechecks a finished group read-only and saves a separate `readjudication.json`; it never rewrites `group.json` or reruns attempts.

## CPU checks

Command: `python -m unittest discover -s grpo_workstation_lab/tests -p test_group_rollout.py -v` — three tests passed on 2026-09-28. They check #104 (`rich_3067`) train membership, distinct commands/seeds/paths, rejection of a mismatched exact completion token, and prepared archive HEAD. `python -m py_compile grpo_workstation_lab/adapters/group_rollout.py` passed. A `--dry-run` command with #104, seed base 1000, loopback URL, and the evaluation-contract JSON as a **syntax-only placeholder** for `--server-config` produced six planned commands without starting Docker or a model. It captured snapshot SHA256 `c0438941340c2920daf0b8f2738752b3d7bac9c70b69ec1e264b95927880f4ae`.

On 2026-09-28, three CPU tests passed, including the prepared archive HEAD check. The live R0SMOKE group had already finished; `python grpo_workstation_lab/adapters/group_rollout.py --group-dir grpo_workstation_lab/experiments/R0SMOKE/group --readjudicate` accepted all six saved attempts. Each had two exact captured model calls and `verification.resolved=false`. The [readjudication](../experiments/R0SMOKE/group/readjudication.json) records original and new status/reason, source hashes, and timestamp. The original `group.json` remains `incomplete` as historical evidence; the readjudicated group is complete with zero of six grader-resolved. This 1,024-output-token, two-step smoke is diagnostic, not the 65,536-token qualification gate.

Example dry-run with a real server configuration snapshot:

```sh
python grpo_workstation_lab/adapters/group_rollout.py \
  --task rich_3067 --group-dir grpo_workstation_lab/runs/qat_base_104_seed1000 \
  --base-url http://127.0.0.1:8000/v1 \
  --server-config grpo_workstation_lab/configs/actual_qat_server.json \
  --seed-base 1000 --dry-run
```

Remove `--dry-run` only when a matching pinned local QAT server, Docker budget, and GPU lease are available. The actual server configuration file in the example does not yet exist. The runner Python is `benchmarks/agent-env/bin/python`; `run_one.py` remains unchanged.

## Qualification limits

- The evaluator froze the train/validation/test assignment for Stage A. The contract remains internal and historical corpus exposure limits external holdout claims.
- The wrapper validates the input ceiling **after** a call. `benchmarks/resum_context.py` enforces only a total context window and may issue a request above 32,768 input tokens before the controller rejects it. A compliant target-length run needs a lab-only pre-request cap or a reviewed runner/context-manager change.
- The captured `selected_logprobs` are exact to the saved server response. The lab opt-in now sends `top_k=0` per request, and admission requires that value in each captured call. The local QAT generation config still defaults to `top_k=64`, so a direct vLLM override check and independent model/server raw-policy log-probability parity remain required before a raw-policy GRPO objective uses these values.
- A runner error, timeout, interrupted task, missing capture, or failed admission remains an invalid group member. The controller preserves artifacts and gives no automatic retry or infrastructure-only exclusion. Its timeout terminates the runner process group; Docker daemon containers may need separate inspection after abrupt termination. The opt-in Docker single-file limit is not a total artifact disk quota, so the lab still needs disk monitoring or a quota.
- The QAT updated-policy guard in `run_one.py` remains BF16-only. This adapter covers the base-policy group; it cannot prove post-update adapter synchronization or resume.
