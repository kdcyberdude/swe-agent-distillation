# OpenScience native fake v7 CPU candidate

V6 failed before Docker with `OSError: AF_UNIX path too long`: its proposed host socket pathname was 120 bytes. V7 binds the same `private/relay/model.sock` socket through `/proc/self/fd/N/model.sock` after opening the existing private relay directory. It holds that directory FD until the host relay closes, then unlinks the socket and closes the FD. The Docker mount source and guest socket path remain unchanged. No Docker, GPU, native CLI, task, or verifier was run for v7.

The actual v7 proposed socket pathname is 120 bytes. The CPU test created a longer real pathname, bound it through the short alias, observed the socket file in the intended directory during the attempted launch, and checked unlink plus closed FD after exit. The six inherited v6 tests cover strict Docker inspect mutations, private source snapshot, inert execution without `--execute`, exact-ID cleanup after simulated ambiguous launches, and durable unresolved ownership. All **7/7** passed with:

```sh
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_native_cli_fake_v7 -v
```

| Artifact | SHA-256 |
| --- | --- |
| `tests/native_cli_fake_v7.py` | `fe4834fbffb070d9d8121a94039454de1ada2f0523119ca3e88ea1f6d08be52d` |
| `tests/test_native_cli_fake_v7.py` | `5219d850a533c2d354a5a895d94a05bc41df5fd1061f5155d7ddeed867e696f0` |
| `configs/openscience_native_fake_v7_proposal.json` | `a667f708835c9003b955e653fed19c090fb39926bf3f158fc0a4c92ab46d8a02` |
| `configs/openscience_native_fake_v7_lease_manifest_candidate.json` | `310b47ce9e4a9fa1e6bc3e4ccc8f102db80f6579c7e15fd2c003208bbaa66d07` |

The v7 proposal and lease manifest candidate retain v6's pinned native binary, vendor revision, v1 adapter, v3 relay, Docker image ID, deterministic fake model ID and behavior, five mounts, 2 CPU/8 GiB/128 PID container limits, host reservation, 120-second external limit, 135-second unit limit, 155-second terminal reservation, and zero retries. V7 uses separate create-only output `OPENSCIENCENATIVEFAKEV7` and sibling lease artifact root `OPENSCIENCENATIVEFAKEV7_LEASE`. The exact proposed command is:

```sh
/usr/bin/timeout -k 5s 120s /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/tests/native_cli_fake_v7.py --execute --output-dir /home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/experiments/OPENSCIENCENATIVEFAKEV7
```

This is a CPU candidate pending independent exact-byte review and parent launch. The v6 terminal receipt remains a failure; v7 has no observed Docker/native result. Parent should keep v6's source/image/admission gates and exact-container reconciliation before releasing the Docker lease.
