# OpenScience v3 transport: independent CPU review

Reviewed 2026-09-29 05:35 UTC. I changed no implementer source, launched no Docker container or GPU job, and did not run a task or verifier.

## Verdict

- **PASS, narrowly, for one parent-authorized disposable fake-upstream Docker bridge diagnostic.** Before launching, the parent must recheck the exact hashes below, acquire the shared Docker/CPU/RAM lease, impose an external 150-second stop with owned-container reconciliation, and use the fake model only. The proposed diagnostic is useful for proving the guest numeric UID can reach the host-owned 0600 socket, Docker actually has network `none` and only the two intended mounts, SSE crosses the guest bridge, and its owned container is removed. A passing receipt must be checked against live Docker state after exit; the script's cleanup booleans alone are insufficient if externally killed.
- **FAIL for a real OpenScience task or a live model-server connection.** The v3 CLI intentionally rejects `--execute`; `run_episode(plan, task)` still accepts caller-supplied, unvalidated dictionaries, and its v3 source gate checks relay existence rather than a fixed v3 relay digest. The Docker diagnostic does not run the native OpenScience binary or verifier. Guest config/data/cache writeability, effective CLI permissions, task tool calls, full episode cleanup, and a versioned shared-lease launcher are still unproved. A real-task admission must include a separate bounded fake-native CLI gate, validated/frozen plan and server identity, source/image hashes, and full terminal reservation that includes the up-to-2400-second bootstrap, agent deadline, verifier, and cleanup.

## Exact reviewed bytes

| Artifact | SHA256 |
| --- | --- |
| `adapters/openscience_socket_relay_v3.py` | `d22059b685b59facfb8d2ab3db641ae8000f7cdbcd3df60060fce86340c84266` |
| `adapters/run_one_openscience_v3.py` | `4812a66fc61660fe30c4e9646bc942f539476bc698ab9987b95af969e0bd1fd5` |
| `tests/docker_fake_bridge_v3.py` | `b29c991b4d6c8491788aa95f30984cd32960be32f041d984bc2917a831e6219e` |
| `tests/test_openscience_socket_relay_v3.py` | `da3b0ac7fe90cc72454658a70e8567d351100128a87c9aa923359d63c926820e` |
| `tests/test_run_one_openscience_v3.py` | `a9a70b6ca9c8e8b96441f82c9da1fe058ebab8a4963b857e14c2e881dc5f91da` |
| `benchmarks/telemetry_proxy.py` | `09c42a5f228862d24764ad2d16f12b25844cf5bc2b781f90410caa6c0eac8679` |
| `benchmarks/run_one.py` | `83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863` |
| Native OpenScience 2.0.144 binary | `892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab` |

The inherited v1/v2 adapter and v2 relay digests match the v2 independent review. The local vendor clone is still at `f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58`; the frozen cohort and focused-task manifest match the v1 source gate. This review does not establish that the binary implements the intended tools inside Docker.

## Reproduced CPU evidence

`benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_openscience_socket_relay_v3 openscience_workstation_lab.tests.test_run_one_openscience_v3 -v` passed **5/5**. The v3 dry-run for `rich_3471`, pinned runtime SHA, `gemma-local`, `http://127.0.0.1:8000/v1`, and the saved Agentic server config exited 0 and printed the frozen task plan and relay/telemetry hashes. Adding `--execute` exited 1 with `Parent admission and Docker diagnostic required; v3 CLI is dry-run only`, without creating the planned output directory. Invoking the Docker diagnostic without `--execute` exited 1 before Docker or its receipt directory existed.

I independently ran a host-local fake upstream through **the actual** `benchmarks/telemetry_proxy.py`, v3 Unix relay, and v3 TCP bridge. `GET /v1/models` returned 200; `POST /v1/chat/completions` returned 200 with a delayed second SSE chunk containing a `bash` tool call and `[DONE]`; `GET /v1/admin` returned 403. The fake upstream saw only the two allowed paths. This establishes the host-side chain, not guest namespace or native CLI behavior.

I separately sent ten raw fault requests through the bridge against a fake upstream: duplicate Host, folded header, query variant, absolute-form URL, chunked request, missing POST length, extra bytes/pipelined admin request, GET body, Upgrade, and invalid header-name byte. They returned 400, 403, or 411 as appropriate, and **zero** requests reached the fake upstream. The supplied tests also exercise a valid request followed by a later pipelined request; only the first reached upstream.

## Source audit and remaining risks

1. **Route/framing gate:** `read_request()` requires a complete header and exact `(method, path)` of `GET /v1/models` or `POST /v1/chat/completions` before it opens a host TCP connection. It caps headers at 16 KiB and body at 32 MiB, requires one Host and at most one Content-Length, rejects transfer encoding/upgrade/expect and bytes already queued after a body, and rewrites `Connection: close`. The host handler then forwards one request and one streamed response. Later requests cannot reach upstream on that connection. The 32 MiB body cap is a proposed limit; whether actual long-context task calls fit it remains unmeasured.
2. **Response/lifecycle bounds:** `read_request()` restores blocking mode after its nonblocking peek, removing the earlier 10-second socket timeout. The host handler has a 120-second upstream receive timeout but no explicit downstream `sendall` timeout or response-byte cap. A stalled guest could occupy a relay handler until the containing job is stopped. This is acceptable for the externally capped fake diagnostic, but needs a bounded native episode/lifecycle test and timeout repair if observed in real usage. `daemon_threads=True` also means `server_close()` alone does not prove all handler threads ended.
3. **Guest identity and mounts:** v3 launches only the bridge as numeric host UID:GID, then probes `GET /v1/models` from that guest UID before launching OpenScience. The parent fake diagnostic will test actual user-namespace mapping and the read-only socket mount. The real runner mounts `/agent_home` from a host-owned `private` directory; v2 creates `private/config` but does not precreate `/agent_home/data` or `/agent_home/cache`, despite setting both as native runtime directories. Since the agent CLI runs as guest root with all capabilities dropped, write access is uncertain and may fail on a rootful daemon. This is a source-based risk, not a measured failure; test it with a fake-native CLI before a real task.
4. **Freeze/admission:** `v3.source_gate()` pins the telemetry proxy and inherited v2 sources but only checks that its own relay file exists; it does not compare the v3 relay or adapter to the reviewed hashes. The parent can freeze exact bytes for the fake diagnostic, but a real launcher must enforce those pins, validate the original first-24 plan and model-server revision/endpoint, and create an auditable shared lease. The inherited `run_episode` checks that the output path is new and closes the container before verifier use, but does not revalidate a caller-supplied plan. Its 900-second agent deadline is not a total episode limit because bootstrap alone has a 2400-second alarm.
5. **Diagnostic scope:** `docker_fake_bridge_v3.py` does not launch the native OpenScience binary, a task workspace, telemetry proxy, model, or verifier. Its fake model returns a two-chunk SSE tool response and logs visited routes. It declares 2 CPUs, 2 GiB memory/swap ceiling, 64 PIDs, no capabilities, no-new-privileges, network `none`, and exactly a disposable socket directory and relay source bind mount. Source inspection found no Docker-socket/home/model/hidden-test mount. The parent must still reconcile the named container and host relay after the external cap, since abrupt termination may bypass the script's `finally` cleanup and receipt write.

The next admissible action is the single fake-upstream Docker diagnostic under the parent scheduler. A pass would justify a separate bounded native OpenScience fake-model diagnostic, not a quality comparison or live task yet.
