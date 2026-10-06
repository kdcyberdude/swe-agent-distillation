# OpenScience native fake v9 independent prelaunch review

Reviewed 2026-09-29, read-only. **PASS for one parent-admitted, bounded fake-provider native CLI diagnostic using these exact v9 bytes, subject to fresh resource/Docker admission and exact terminal reconciliation.** No v9 Docker container, native CLI, service, lease, or GPU work was launched by this review.

## Failure addressed and exact change

V8's [`events.jsonl`](../experiments/OPENSCIENCENATIVEFAKEV8/events.jsonl) records `MessageContextWindowError` at 7,570 then 7,578 estimated input tokens above the fake model's 6,451-token safe input budget. Its terminal `done` event had exit 1 and zero input/output tokens. The [`parent terminal summary`](../experiments/OPENSCIENCENATIVEFAKEV8/parent_terminal_summary.json) records one model-list GET, zero provider chat POSTs, a passing strict Docker inspect and guest bridge check, and removed owned container/socket with the lease reconciled. This was a fake-model declaration failure before inference, not a real-model or task result.

`diff -u` of [`native_cli_fake_v8.py`](../tests/native_cli_fake_v8.py) and [`native_cli_fake_v9.py`](../tests/native_cli_fake_v9.py) found the expected versioned proposal/snapshot/container names and one operational change: `prepare()` declares `context=65536` and `max_output=32768` instead of `8192` and `1024`. The deterministic fake responses, tool fixture, source/image pins, isolation and mount validation, ownership recovery, and cleanup code are otherwise byte-equivalent. The v9 [`test`](../tests/test_native_cli_fake_v9.py) adds one generated-config assertion; its other changes are versioned import/path names. This declared fake envelope should admit the observed ~7.6k initial request, but actual OpenScience admission remains to be observed and does not qualify a real 65,536-token model call.

## Exact bytes and CPU checks

| Artifact | SHA-256 from `sha256sum` |
| --- | --- |
| [`native_cli_fake_v9.py`](../tests/native_cli_fake_v9.py) | `359280389946ce9ac5ed4cbef541e0491ec17caaa170e21bf0e44a7a784bdf7a` |
| [`test_native_cli_fake_v9.py`](../tests/test_native_cli_fake_v9.py) | `d8a917ae25b964870f41dbb37ea10c49b041ae017c90b06e27d59062a31fe53f` |
| [`proposal`](../configs/openscience_native_fake_v9_proposal.json) | `d96991bc2cce402ab5a65dd1efd0d667952bcbea091a6cf914c09708975f6b5d` |
| [`lease manifest candidate`](../configs/openscience_native_fake_v9_lease_manifest_candidate.json) | `f9bd0100354725c9b2b94bbecf61e1d3ba85a8600caaf2e7acb919b192906712` |

The proposal's source/test digests and lease candidate's proposal digest match these bytes. `jq` confirms the proposal and lease candidate command arrays are equal. The command uses `/usr/bin/timeout -k 5s 120s`, exact `/home/kd/anaconda3/bin/python3.12`, and the v9 script/output path. `sha256sum` also reproduced the unchanged native binary `892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab`, imported v1 adapter `404cd2f607aa35f4b6a515e44cd44677e25334c23002b5d0566d23d15fa19805`, and relay `d22059b685b59facfb8d2ab3db641ae8000f7cdbcd3df60060fce86340c84266`; the vendor checkout reports `f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58`. Docker image identity still requires parent's fresh Docker preflight.

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /home/kd/anaconda3/bin/python3.12 -m unittest openscience_workstation_lab.tests.test_native_cli_fake_v9 -v` passed **9/9** in 6.197 seconds. The tests cover the new context/output config, actual long-path AF_UNIX alias bind and cleanup, strict configured/live mount modes, image/isolation/limit spoofing, source snapshot, and ambiguous container ownership. Direct script invocation without `--execute` exited 1 with `no Docker action taken`; the v9 output and sibling lease root remained absent after tests.

## Launch envelope and limit

The frozen lease candidate requests four host CPU threads, 8 GiB peak plus 4 GiB reserve, one Docker slot, no GPUs or ports, 1 GiB output quota, 135-second unit runtime, 10-second stop timeout, and an estimated 155-second terminal reservation. The internal CLI deadline is 45 seconds, its subprocess bound 60 seconds, and the external command is capped at 120 seconds plus 5 seconds kill grace. Parent should copy the exact candidate manifest to the separate `OPENSCIENCENATIVEFAKEV9_LEASE` root only after comparing these four digests and reconciling current Docker/CPU/RAM/disk capacity. Post-run success still requires a provider chat/tool round trip, fixture value 42, terminal `done`, exact owned-container removal, socket cleanup, unit/process end, and lease reconciliation. A pass would establish only fake-provider native plumbing, not a real task or model quality.
