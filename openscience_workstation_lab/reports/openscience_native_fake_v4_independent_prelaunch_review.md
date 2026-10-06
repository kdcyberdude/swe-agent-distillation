# OpenScience native fake v4 independent prelaunch review

**Decision: FAIL for the proposed one-shot Docker launch as frozen.** The diagnostic is appropriately limited to a fake provider and disposable fixture, but its terminal pass criterion can accept a container whose inspected mount sources, read-only flags, capabilities, and CPU/RAM/PID ceilings violate the proposal. I changed no candidate files and launched no Docker container, GPU job, service, or lease.

## Reviewed identity and CPU checks

| Artifact | SHA-256 |
| --- | --- |
| [v4 proposal](../configs/openscience_native_fake_v4_proposal.json) | `b779e77045a6e90ed9830785ca186a38dde6f2b72186376799439879431910a7` |
| [v4 diagnostic](../tests/native_cli_fake_v4.py) | `5b80eba192027c54540201e3e13b6ddc8620f14ffd6eb5c6bb12c67a0b76b027` |
| [v4 tests](../tests/test_native_cli_fake_v4.py) | `cf25b250c0720392e2b6b80392bf0186757bfa03a770526f0f6c71f15b6bd428` |
| [candidate report](openscience_native_fake_v4_cpu_candidate.md) | `538f477e60b68ef7244d8e85c8ad7251f3f7f4f659f4676a771c5ecb9e8c9f1c` |
| Imported v3 relay / v1 config adapter | `d22059b685b59facfb8d2ab3db641ae8000f7cdbcd3df60060fce86340c84266` / `404cd2f607aa35f4b6a515e44cd44677e25334c23002b5d0566d23d15fa19805` |
| Installed native binary | `892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab` |

The imported sources and installed `@synsci/openscience-linux-x64@2.0.144` binary match the source gate. The local vendor checkout reports commit `f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58`. The existing provenance and [v3 fake Docker terminal review](openscience_v3_fake_docker_terminal_review_v1.md) identify image ID `sha256:cfe2b87f4c7ccc19af13166aaf565e42925f7f157cf03b5d0914aa66107f415a` and demonstrate the route-limited guest bridge. I did not run `docker image inspect`, so current image identity remains a parent admission check; the v4 `source_gate()` requires that ID at execution. The v4 script does not pin its own hash; the parent launcher must compare its exact bytes with this review before launch.

`benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_native_cli_fake_v4 -v` passed **4/4**. The `-m ...native_cli_fake_v4 --output-dir .../OPENSCIENCENATIVEFAKEV4` call without `--execute` refused before creating that directory. These are CPU tests; none proves native CLI behavior inside Docker.

## Blocking inspect and receipt defect

The source records Docker `HostConfig` network, mounts, capabilities, security options, memory, swap, NanoCPUs, and PID limit. It rejects only network mode other than `none` and a mount **target set** mismatch. It does not compare mount **sources**, read-only flags, `CapDrop`, `SecurityOpt`, memory/swap, CPU, or PID values with the command contract. Thus `status=pass` would imply checks that did not occur, especially the proposal criterion “actual inspected mounts and limits match request.” A wrong mount source could expose an unintended host path while keeping the same guest target.

I reproduced this fail-open path without Docker using mocked inspect and native subprocess returns. The injected inspect reported `/workspace` sourced from `/home/kd/.aws`, all expected read-only mounts as writable, empty `CapDrop` and `SecurityOpt`, `Memory=0`, `NanoCpus=0`, and `PidsLimit=0`, while retaining `NetworkMode=none` and the five expected targets. With the fixture/provider/terminal inputs mocked successful, `run()` wrote **`receipt.status=pass`**. This is a contract test of the acceptance logic, not a claim that Docker actually changed these settings. The supplied tests assert intended argv but never test this inspect drift.

**Required repair:** compare the inspected five source/target/read-only triples exactly with the prepared workspace, private directory, relay directory/source, and pinned native binary; require no extra mounts. Require actual `CapDrop=ALL`, `no-new-privileges`, 8 GiB memory and swap ceiling, 2 CPUs, and 128 PID ceiling, with Docker's canonical inspected value forms handled explicitly. Fail the receipt before native CLI execution on any mismatch. Add one negative test for source/readonly drift and one for resource/security drift, then freeze new source/test/proposal hashes for another independent verdict. Parent should also enforce reviewed script/proposal hashes in its launcher.

## Scope and other limits

The proposed command is an exact one-shot `/usr/bin/timeout -k 5s 120s` around the lab venv Python module with `--execute` and a new lab-local output directory. The proposal reserves four host CPUs, 12 GiB host RAM, one Docker slot, no GPU/port, a 135-second unit runtime plus 10-second stop, and 155 seconds for terminal reconciliation; the script asks Docker for network `none`, two CPUs, 8 GiB RAM with no swap extension, 128 PIDs, all capabilities dropped, and no new privileges. The source mounts only disposable workspace/private state, a private socket directory, reviewed relay source, and the pinned binary; it passes a literal isolated environment with no inherited provider credentials and a placeholder API key. The fake upstream binds host loopback on an ephemeral port and accepts only local `/v1/models` and `/v1/chat/completions` through the reviewed relay. There is no paid endpoint, host network, SRE task, hidden-test mount, or verifier in the proposed command. These are source and proposal findings; actual container properties have not been observed for v4.

The fake provider emits a deterministic `bash` tool call and then a final answer after a tool-role message; the script checks the offered model/tool, returned tool result, fixture value 42, zero CLI exit, and a completed native JSONL `done` event with no children. This is a reasonable *test hypothesis*, not a proven native protocol: the supplied provider test calls the fake HTTP handler directly, while the native CLI has not yet run. A successful later receipt must preserve actual request metadata, guest writeability, CLI events, inspected Docker state, and terminal cleanup, then be corroborated by parent live container/process reconciliation. Source drift before `prepare()` and abrupt external timeout can leave no `receipt.json`; parent admission and timeout reconciliation must record those terminal errors. The reviewed v3 relay still has no explicit downstream response-size/send deadline, so the external cap remains necessary.

The previous v3 terminal pass qualifies only the guest socket/route bridge. Even a repaired and passing v4 fake-native diagnostic would not qualify a real model, task reset/verifier, episode budget, or benchmark solve rate.
