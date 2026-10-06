# OPENSCIENCEFAKEDOCKERV3 independent terminal review

Reviewed 2026-09-29 05:42 UTC, read-only. **Verdict: PASS for the bounded fake-upstream Docker bridge diagnostic only.** It provides actual guest-namespace socket and route evidence, and the owned resources are terminal. It does not run the native OpenScience CLI, a real model, task reset, verifier, or benchmark episode; it says nothing about solve rate or readiness for a real task.

## Frozen execution and admission

| Evidence | Observed value |
| --- | --- |
| Manifest SHA256 | `86d5be72d51e63090743bf8097a5d6e5202f67e98204e19fccd16b3571180cc0` |
| Diagnostic source SHA256, snapshot and current | `b29c991b4d6c8491788aa95f30984cd32960be32f041d984bc2917a831e6219e` |
| v3 relay SHA256 | `d22059b685b59facfb8d2ab3db641ae8000f7cdbcd3df60060fce86340c84266` |
| Prior independent review SHA256 | `44b8ec5b363279808d238d3c6f9913b3ae39570717318b978ec6fa358fa6a471` |
| Admission / launch / receipt SHA256 | `90366e6fb6ed57a311b852a411fa9c7cbdf92a7ae11564ac19754aa03d0bbba9` / `6f63af546cadbcfd2bd4490feab1605c7e769ef0169e7ae06f111649fc647fd0` / `acf4a0435bdbed3994b8206495f71b8b858f07d69bff1b4956c229f1657f0eb9` |
| Docker image digest | `sha256:cfe2b87f4c7ccc19af13166aaf565e42925f7f157cf03b5d0914aa66107f415a`, matching admission and current image inspect |

The admitted command was `/usr/bin/timeout -k 5s 150s /usr/bin/env PYTHONPATH=/home/kd/Desktop/proj/gemma_swe /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/tests/docker_fake_bridge_v3.py --execute --output /home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/experiments/OPENSCIENCEFAKEDOCKERV3/receipt.json`. Parent launched it as `grpo-lab-opensciencefakedockerv3.service` with configured `RuntimeMaxSec=165`, `TimeoutStopSec=10`, `KillMode=control-group`, four CPU quota, 8 GiB host memory cap and zero cgroup swap. The shared lease reserved four CPU threads, 4 GiB host RAM, one Docker slot, no GPU or port, and a 185-second estimated terminal window. Inside Docker, the frozen source requested `--network=none`, 2 CPU, 2 GiB RAM/swap ceiling, 64 PIDs, all capabilities dropped, and `no-new-privileges`. The launch call returned 0 and a systemd invocation ID; that return code proves unit creation, while the later observed unit success and receipt establish completion.

## Diagnostic outcome

The create-only [receipt](../experiments/OPENSCIENCEFAKEDOCKERV3/receipt.json) reports `status=pass`, full owned container ID `cfadeb64e4a9d97a5f8457860d642cfa4be4755961bad85f83c25e1f23b01756`, and Docker-inspected network mode `none`. It records inspected mount **destinations** `/bridge_socket` and `/bridge/relay.py` only. The frozen Docker command supplies only a disposable Unix-socket directory and the relay source at those destinations, both read-only. The receipt did not preserve inspected mount source paths, read-only flags, or effective capabilities; those details are therefore command/source evidence rather than independently recoverable post-exit Docker state.

The source starts the guest bridge via `docker exec -u 1000:1000 -d`, then executes the probe with the same numeric guest UID:GID. Its recorded success shows the guest reached the host-owned 0600 Unix socket through `127.0.0.1:9000`: model-list HTTP 200, chat HTTP 200 with a `bash` tool-call SSE payload and `[DONE]`, and `/v1/admin` HTTP 403. The fake upstream log contains exactly `GET /v1/models` and `POST /v1/chat/completions` with a two-byte request body, and no admin request. The fake handler sent two chunks separated by 0.1 seconds, but the guest probe read the complete body before checking it; **incremental first-event latency was not measured**.

The receipt records `container_removed`, `host_relay_stopped`, and `fake_model_stopped`. Independent live checks found the exact container ID absent from `docker inspect`, no container with the diagnostic name in `docker ps -a`, no running Docker container at all, no matching fake diagnostic/bridge process, and no `/tmp/openscience-v3-fake-*` directory. The shared state records this lease ended at `2026-09-29T05:40:17.010436+00:00`; `active_lab_jobs` and other active leases are empty. The user unit is now inactive with `MainPID=0`, `Result=success`, and `ExecMainStatus=0`. The lease began at `05:40:06.569095`, so parent-reconciled reserved time was **10.441 seconds** (four CPU slots for about 41.77 reserved slot-seconds); actual CPU time was not measured. Its receipt file was written about 1.37 seconds after lease start. The remaining reserved interval includes parent reconciliation overhead.

Admission and terminal `nvidia-smi` snapshots show the same two unrelated GPU-6 processes, PIDs 75115 and 412693, at 386 and 23,022 MiB; this job requested no GPU, and the frozen diagnostic imports no GPU runtime. No unrelated Docker stop or prune appears in the frozen command path. Existing unrelated exited/created Docker objects remain; only the diagnostic's named container was removed.

## Evidence limits and next gate

The transient systemd unit has been garbage collected (`LoadState=not-found`), so a later `systemctl show` reports default runtime properties and no `MemoryPeak` or `CPUUsageNSec`. The recorded launch command and admission establish configured limits; they are not measured resource peaks. The journal retained the start line but no useful per-cgroup accounting. The receipt and exact-container absence, plus closed lease, support clean terminal ownership; they do not prove every internal daemon thread's intermediate lifetime.

The next meaningful gate is a parent-admitted, bounded **native OpenScience CLI against a fake model** inside the intended sandbox. It should record actual guest `/agent_home` data/cache writeability, effective config and tool permissions, actual model requests through the bridge, terminal JSONL, timeout cleanup, and full inspected mount source/read-only/capability details. A real task launcher still needs validated frozen task/model/source/image identity and a total reservation that includes bootstrap, agent, verification, and cleanup. The current result must remain classified as a fake bridge pass, not a harness or pass-rate result.
