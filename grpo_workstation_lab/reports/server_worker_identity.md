# New vLLM worker process identity

`adapters/server_worker_identity.py` is a CPU-only, read-only capture/compare
adapter for a **new parent-launched** local vLLM systemd user service. No live
service or GPU was used while implementing it. The historical R0SMOKE server
workers are gone and cannot be attested retrospectively.

Run `capture` before and after the exact request batch, with the same unit,
server config, URL, expected UUIDs, and expected GPU worker count. Example
for a newly leased three-worker pipeline (replace UUIDs/unit/paths with the
parent's actual manifest):

```sh
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/server_worker_identity.py capture \
  --server-config /absolute/new/server_config.json \
  --base-url http://127.0.0.1:8021/v1 --unit NEW_UNIT.service \
  --expected-gpu-uuid GPU-UUID-1 --expected-gpu-uuid GPU-UUID-2 \
  --expected-gpu-uuid GPU-UUID-3 --expected-workers 3 \
  --output /absolute/new/worker_before.json
# Issue the bounded, exact-token requests here.
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/server_worker_identity.py capture \
  --server-config /absolute/new/server_config.json \
  --base-url http://127.0.0.1:8021/v1 --unit NEW_UNIT.service \
  --expected-gpu-uuid GPU-UUID-1 --expected-gpu-uuid GPU-UUID-2 \
  --expected-gpu-uuid GPU-UUID-3 --expected-workers 3 \
  --output /absolute/new/worker_after.json
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/server_worker_identity.py compare \
  --before /absolute/new/worker_before.json --after /absolute/new/worker_after.json \
  --output /absolute/new/worker_comparison.json
```

Capture reads `systemctl --user show` for ActiveState, MainPID, and
ControlGroup; recursively enumerates `cgroup.procs`; records every cgroup
PID's `/proc` start ticks, exact argv, raw command-line SHA256, and cgroup
membership; and maps all `nvidia-smi --query-compute-apps=gpu_uuid,pid`
entries to the expected UUIDs. It rejects missing or extra mapped workers,
compute processes on leased UUIDs outside the service cgroup, frontend argv
drift, unstable membership during capture, and an inactive unit. It requires
the explicit `--logprobs-mode raw_logprobs`, canonical QAT model/alias,
same-environment vLLM binary, and pipeline size equal to the declared worker
count. It saves the full server config and argv digests, `/v1/models`
response, installed vLLM version, and SHA256 values of six relevant installed
vLLM source files. `compare` requires equality of the full two snapshots;
any PID/start-tick, UUID, alias, config, source, or model-list change fails.

This is **process and configuration attestation**, not a resident model or
adapter tensor digest. It does not establish that workers loaded the expected
weight bytes, that the requested token IDs match server tokenization, or that
raw selected log probabilities numerically match the learner. Those require
the separate parity and provenance gates. The caller must bind the expected
GPU UUIDs to the parent-approved resource lease and retain both snapshots
with the request/response archive.

CPU fixture evidence:

```text
benchmarks/.venv/bin/python grpo_workstation_lab/tests/test_server_worker_identity.py
Ran 3 tests — OK
```

The fixtures cover stable frontend/worker cgroup identity, a changed worker
start tick, an unmapped GPU process, processed-logprob configuration, and a
worker moved to another cgroup. No service was launched or queried by these
tests.
