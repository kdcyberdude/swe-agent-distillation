# OpenScience native fake-model v4: CPU candidate

**Status:** prepared for independent exact-byte review. No Docker container, native CLI, GPU, model, task, or verifier was run for this candidate. The earlier `OPENSCIENCEFAKEDOCKERV3` bridge diagnostic passed in a real network-none container; that result does not cover the native CLI.

## Experiment contract

The new `tests/native_cli_fake_v4.py` is a one-shot diagnostic guarded by `--execute`. It pins the existing native OpenScience 2.0.144 binary SHA256 `892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab`, vendor commit `f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58`, v1 config adapter, reviewed v3 route relay, and local sandbox image ID `sha256:cfe2b87f4c7ccc19af13166aaf565e42925f7f157cf03b5d0914aa66107f415a`. No live model endpoint is accepted as an argument: the script starts its own loopback fake OpenAI-compatible server and passes only its ephemeral port to the reviewed private Unix relay.

It creates a new lab-local output directory with a disposable workspace containing `fixture-input.json` (6 × 7), and separate config/data/cache/state/relay directories. The config uses the existing `config_for()` with `local/fake-native-v4`, model URL `http://127.0.0.1:9000/v1`, bash/read/edit/write allowed, and web/network/MCP tools denied. It mounts only that workspace, private state, socket, reviewed relay source, and pinned native binary. The guest has Docker network `none`, 2 CPUs, 8 GiB memory and swap ceiling, 128 PIDs, all capabilities dropped, and `no-new-privileges`. Both bridge and native CLI run as the host numeric UID:GID, matching the 0600 socket owner; this **differs from the current v3 real-task transport**, whose CLI still runs as guest root. The diagnostic checks guest writeability of config/data/cache/state/workspace before starting the CLI.

The fake provider returns a deterministic `bash` tool call if the native request offers `bash`; its command reads the disposable input and writes `fixture-result.json` with value 42. It returns a final answer after the CLI submits a tool result. The script checks the actual requested model alias, tool offer, tool result return, fixture output, zero CLI exit, and native JSONL `done` event. It records limited request metadata, CLI stdout/stderr, inspected Docker network/mount source/read-only flags/capabilities/resource limits, native config hash, and terminal cleanup. It never reads the SRE task manifest, launches a real model, or invokes the task verifier. The fake provider protocol is derived from the pinned vendor `tooling/harbor/native-smoke/task/environment/provider.py`; native compatibility remains unmeasured until the parent runs the gate.

## CPU evidence

`benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_native_cli_fake_v4 -v` passed **4/4**: disposable config and permissions, isolated/capped Docker argv, fake provider's tool-then-final responses, and forced native-failure cleanup with mocked Docker. `py_compile` passed. Invoking the diagnostic without `--execute` exited 1 with `Native diagnostic requires parent-owned --execute; no Docker action taken`; its proposed output directory remained absent.

| File | SHA256 |
| --- | --- |
| `tests/native_cli_fake_v4.py` | `5b80eba192027c54540201e3e13b6ddc8620f14ffd6eb5c6bb12c67a0b76b027` |
| `tests/test_native_cli_fake_v4.py` | `cf25b250c0720392e2b6b80392bf0186757bfa03a770526f0f6c71f15b6bd428` |
| `adapters/openscience_socket_relay_v3.py` | `d22059b685b59facfb8d2ab3db641ae8000f7cdbcd3df60060fce86340c84266` |
| `adapters/run_one_openscience_v1.py` | `404cd2f607aa35f4b6a515e44cd44677e25334c23002b5d0566d23d15fa19805` |

The versioned [manifest proposal](../configs/openscience_native_fake_v4_proposal.json) records the exact command, expected CPU/RAM/Docker lease, externally capped 120-second process, 135-second unit runtime, 10-second stop interval, 155-second proposed terminal reservation, no retries, and success criteria. The parent must reconcile live container/process state before and after any launch. Its command is:

```sh
/usr/bin/timeout -k 5s 120s /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python \
  -m openscience_workstation_lab.tests.native_cli_fake_v4 --execute \
  --output-dir /home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/experiments/OPENSCIENCENATIVEFAKEV4
```

The output is create-only. A passing receipt must also be checked against live Docker and process state; a hard external kill can bypass the script's `finally` block.

## Limits and next gate

The fake provider is deterministic, so this is a transport/config/tool lifecycle check, not an SRE quality or model accuracy test. Its 8,192-token config, 45-second native CLI deadline, and disposable one-tool calculation do not qualify the long context or real task. The current real adapter still lacks frozen v3 self-hashes, validated parent admission, and a terminal reservation including bootstrap and verifier. If the fake-native gate passes, the next step is to version the real adapter with the proven guest user/writable state layout, frozen plan/source/image checks, and one bounded actual task episode; retain the existing grader and reset semantics.
