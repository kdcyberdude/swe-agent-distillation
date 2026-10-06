# OpenScience native fake v8 CPU candidate

The reviewed v7 live run created its owned Docker container but failed before the native CLI. Docker omitted `ReadOnly` in `HostConfig.Mounts` for its two writable binds; v7 required an explicit `false`. The live `Mounts.RW` values matched the requested modes. The child persisted an unresolved-container receipt. The parent then matched exact name, full invocation marker, image ID, process command, limits, all five configured and live mounts, removed only the proved container ID, verified its absence and reconciled the lease. See `experiments/OPENSCIENCENATIVEFAKEV7/parent_terminal_summary.json` and the exact ownership proof there.

V8 changes only the configured-mount interpretation: an omitted `ReadOnly` is accepted as `false` for a mount declared writable. Read-only binds still require explicit `true`, and all five live `Mounts.RW` values must match. The existing image, name, marker, 64-hex ID, mount sources/targets, namespace, privilege, CPU/RAM/PID, isolated environment, exact-ID removal and durable unresolved paths remain. The short directory-FD AF_UNIX socket bind and cleanup from v7 remain.

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /home/kd/anaconda3/bin/python3.12 -m unittest openscience_workstation_lab.tests.test_native_cli_fake_v8 -v` passed **8/8**. The new test accepts the observed omitted false flags, and rejects a true flag on a writable bind, a missing true flag on a read-only bind, and a contrary live RW value. The seven inherited CPU tests include an actual long-path socket bind/cleanup and ambiguous Docker-launch ownership simulations. No v8 Docker or native process was launched.

| Artifact | SHA-256 |
| --- | --- |
| `tests/native_cli_fake_v8.py` | `13af63b0e93d94154d2bb767ab4ef9c162b6956aa78fa386320cce49f90a64dd` |
| `tests/test_native_cli_fake_v8.py` | `c84e30e891c7433b7fb319736fdbfb8051496463f01960d4142f92ca2a15ff9d` |
| `configs/openscience_native_fake_v8_proposal.json` | `d3f15a4a7408a8782f99d0f7d73bfaec0055b6ffcdd96087c9f56cdbbeb671d4` |
| `configs/openscience_native_fake_v8_lease_manifest_candidate.json` | `8002bdab6e3d2fac048affd8a8dc89256a9c850af8a3c9a54db789118179fd47` |

The exact proposed command uses `/home/kd/anaconda3/bin/python3.12` under `/usr/bin/timeout -k 5s 120s`, with four host CPU threads, 12 GiB total RAM reservation, one Docker slot, no GPU, 135-second systemd cap, and 155-second terminal reservation estimate. The create-only output is `OPENSCIENCENATIVEFAKEV8`; the shared lease root is its `_LEASE` sibling. Parent launch awaits independent exact-byte review and fresh admission. A pass would qualify only fake-provider native tool transport, not a real task, verifier, Gemma output, or solve rate.
