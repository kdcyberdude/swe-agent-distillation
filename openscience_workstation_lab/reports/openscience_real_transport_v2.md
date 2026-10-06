# OpenScience isolated transport v2: CPU implementation review

**State:** staged transport and CPU protocol tests. No Docker container, GPU model, task episode, or grader was run by this work. The v2 CLI is dry-run only pending a parent-authorized container protocol gate.

## Implementation

`adapters/run_one_openscience_v2.py` validates the frozen v1 cohort/task plan, native runtime hash, installed benchmark runner hash, v1 adapter hash, and local relay source hash. Its real transport calls the existing runner's `start_workspace`, `bootstrap`, `collect_patch`, and `verify` functions. The acting container starts with `--network=none`, narrow workspace/setup/runtime/private mounts, explicit clean environment, 2 CPUs, 8 GiB memory with no swap, 256 PIDs, dropped capabilities, and `no-new-privileges`. It inspects the **actual** Docker network mode before bootstrap. The existing offline bootstrap commits the baseline, after which v2 records the post-bootstrap Git HEAD. Verification runs only after acting-container removal.

`adapters/openscience_socket_relay_v2.py` binds a private per-episode Unix socket on the host and forwards it only to the exact `127.0.0.1` telemetry origin. The container sees its own `127.0.0.1:9000/v1` through a bridge bound to the mounted socket, while Docker networking remains `none`. Both relay directions have an eight-connection shared cap, four queued connections, and 30-second idle timeout. The host socket is mode 0600. Only the task's public instance ID, repo, and creation date, plus the issue prompt and workspace, enter the acting transport; the hidden test patch stays in the existing verifier.

Telemetry startup has a 10-second readiness cap. Bootstrap has a 2400-second outer cap, and the CLI has its own deadline plus a 30-second outer process timeout. Timeout saves partial JSONL/stderr, then the container is removed. All normal/error paths attempt container and relay cleanup, stop telemetry, and write terminal `result.json`; cleanup failure prevents verification. These are per-episode limits, not an overall campaign cutoff.

## CPU evidence

Five v2 tests passed. One sends a real HTTP chat request with a tool definition through TCP → Unix socket → fake local `/v1/chat/completions` and checks the tool-call response. Others use fake Docker commands to check bootstrap before agent execution, the inspected `none` mode, timeout output, container removal, hidden-test exclusion, and terminal error cleanup. The fail-closed CLI dry-run passed with the pinned installed binary, cohort, source, and a new lab-local output path. No output episode directory was created.

Dry-run command:

```sh
benchmarks/.venv/bin/python openscience_workstation_lab/adapters/run_one_openscience_v2.py \
  --instance rich_3471 --model gemma-local --base-url http://127.0.0.1:8000/v1 \
  --runtime openscience_workstation_lab/runtime/node_modules/@synsci/openscience-linux-x64/bin/openscience \
  --runtime-sha256 892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab \
  --server-config benchmarks/results/agentic-27b/server_config.json \
  --output-dir openscience_workstation_lab/experiments/OPENSCIENCEDRYRUNV2 --deadline 900
```

Source SHA256:

| File | SHA256 |
| --- | --- |
| `adapters/openscience_socket_relay_v2.py` | `834437a1153062f8cf92f3afdc18dca0fdd1305886ec46d8a811898e42d0216f` |
| `adapters/run_one_openscience_v2.py` | `3b03c674b0885afb8caac224302383598367ac6eac7cfcbd5440b07a8e7afda8` |
| `tests/test_openscience_socket_relay_v2.py` | `2fb710ae3e94a90cf9402ca95f5e462a52821cfe398d4b0fd6e5fcb797717670` |
| `tests/test_run_one_openscience_v2.py` | `67dd8b9c630b7dbfbcbaffeadeff2d90646d23bccb18f24afc9598941f9c41a9` |

Pinned imported artifacts: native binary `892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab`; `benchmarks/run_one.py` `83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863`; v1 adapter `404cd2f607aa35f4b6a515e44cd44677e25334c23002b5d0566d23d15fa19805`.

## Unverified gates

The real image has not yet run this bridge or a CLI tool-call round trip. The staged `--execute` CLI intentionally rejects execution; parent review must decide whether to expose it behind a concrete shared resource lease. Effective OpenScience tool permissions, project instruction behavior, environment/mount inspection, JSONL `done` semantics, task bootstrap in this exact container configuration, model sampler behavior, and long-context requests remain unverified. The saved Agentic baseline's longer deadlines and 65,536-token output cap are not matched to this proposed 900-second/8,192-token OpenScience screen; freeze a comparable budget before quality comparison.
