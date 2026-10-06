# OpenScience v3 gated transport: CPU candidate

**Scope:** new versioned transport files only. No Docker, GPU, model, task, or verifier execution occurred in this implementation turn. The real-task CLI still refuses `--execute`.

## Changes and evidence

- `adapters/openscience_socket_relay_v3.py` checks a complete HTTP request before connecting to the host telemetry origin. It allows only exact `GET /v1/models` and `POST /v1/chat/completions`. It rejects CONNECT, absolute-form URLs, query/path variants, unsupported methods, duplicate or missing framing, `Transfer-Encoding`, `Expect`, `Upgrade`, oversized headers/body, and immediately pipelined requests. It forwards exactly one request with `Connection: close`. A request sent after the first request is closed without reaching upstream. Request header and body caps are 16 KiB and 32 MiB; at most eight relay handlers run concurrently. Upstream inactivity timeout is 120 seconds. These are proposed protocol limits, not measured task behavior.
- `adapters/run_one_openscience_v3.py` reuses v2 reset/bootstrap/verifier flow. It mounts only the versioned relay source, runs the guest bridge as the host numeric UID:GID so it can access the 0600 UDS without Docker capabilities, then requires `GET /v1/models` through guest TCP → UDS → host gate → telemetry before launching the native CLI. It records the readiness receipt and inspected `none` Docker network mode. The existing v2 `run_episode` still removes the acting container before patch collection and verifier use. The v3 CLI remains dry-run only.
- The 5/5 CPU unit tests passed using `benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_openscience_socket_relay_v3 openscience_workstation_lab.tests.test_run_one_openscience_v3 -v`. They include positive model-list and two-chunk SSE tool-call transport, denied route/framing/pipelining probes with an upstream call log, numeric bridge user/order, and readiness retry. This is host-local and mocked Docker evidence only.
- The v3 CLI dry-run passed with the pinned native runtime and saved server config. The same command with `--execute` exited 1 before creating its output directory. The diagnostic script without `--execute` exited before Docker. Python compile passed.

| File | SHA256 |
| --- | --- |
| `adapters/openscience_socket_relay_v3.py` | `d22059b685b59facfb8d2ab3db641ae8000f7cdbcd3df60060fce86340c84266` |
| `adapters/run_one_openscience_v3.py` | `4812a66fc61660fe30c4e9646bc942f539476bc698ab9987b95af969e0bd1fd5` |
| `tests/test_openscience_socket_relay_v3.py` | `da3b0ac7fe90cc72454658a70e8567d351100128a87c9aa923359d63c926820e` |
| `tests/test_run_one_openscience_v3.py` | `a9a70b6ca9c8e8b96441f82c9da1fe058ebab8a4963b857e14c2e881dc5f91da` |
| `tests/docker_fake_bridge_v3.py` | `b29c991b4d6c8491788aa95f30984cd32960be32f041d984bc2917a831e6219e` |

The pinned OpenScience source is `f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58`, runtime SHA256 `892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab`. `v3.source_gate()` also pins the existing telemetry proxy SHA256 `09c42a5f228862d24764ad2d16f12b25844cf5bc2b781f90410caa6c0eac8679` and calls the v2 source gate for its existing pinned dependencies.

## Proposed parent-owned Docker diagnostic

After an independent exact-byte review and shared Docker/CPU/RAM lease admission, run one disposable fake-upstream bridge gate from the project root:

```sh
timeout -k 5s 150s benchmarks/.venv/bin/python -m openscience_workstation_lab.tests.docker_fake_bridge_v3 \
  --execute \
  --output openscience_workstation_lab/experiments/OPENSCIENCEFAKEDOCKERV3/receipt.json
```

This command would use the existing `gemma-swe-sandbox:public` image with Docker `--network=none`, 2 CPUs, 2 GiB RAM and swap ceiling, 64 PIDs, dropped capabilities, and only a disposable UDS directory plus relay-source read-only mounts. Its host fake model returns `/v1/models` and a two-chunk SSE tool call. It asserts the guest numeric UID can cross the bridge, an admin route receives 403 without reaching upstream, actual Docker network/mount inspection matches, and the owned container/host relay/fake server are cleaned up. It writes a create-only JSON receipt. The script has not yet been run with `--execute`; all these Docker claims are proposed checks. An external stop still requires lease/process reconciliation.

## Remaining gates

1. Independent reviewer must inspect v3 bytes, especially HTTP parsing, guest bridge UID, and fake Docker diagnostic safety. A source revision should be frozen before any parent-owned launch.
2. Run and evaluate the fake-upstream Docker gate. It tests transport only; native OpenScience CLI config, tool permissions, streamed tool call handling, and cleanup under CLI timeout still need a separate bounded fake-native diagnostic.
3. Before a real task, build a parent-admitted launcher that revalidates the frozen first-24 plan, pins v3 source and image IDs plus model-server revision/endpoint, and records a shared resource lease. `run_episode()` still accepts a caller-supplied plan and the CLI explicitly refuses real execution. The 900-second agent deadline excludes bootstrap, so any terminal reservation must account for bootstrap, verifier, and cleanup.
