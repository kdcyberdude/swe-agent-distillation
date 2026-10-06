# OpenScience fake-native v11: provider request ordering repair

Status: CPU candidate for independent prelaunch review. No Docker or GPU execution is authorized by this proposal.

The independent v10 review found that its gate assumed the first provider POST was the native agent turn. The archived v9 receipt shows POST 0 is auxiliary title generation with no tool offer; POST 1 emits `bash`; POST 3 contains a tool result. V11 accepts that ordering by finding the first emitted `bash` POST for the expected model and requiring a later same-model tool-result POST. It still requires exactly one completed native `bash` event, fixture value 42, and the terminal JSONL event. A tool result before the offer, a missing result, a non-bash offer, or a wrong model fails the CPU gate.

V11 inherits v10's private `/agent_home/config/openscience.json` setting `sandbox.enabled=false`, matching the pinned upstream Harbor task-container convention. The outer task container remains isolated by the unchanged live-inspected Docker controls: `network=none`, no capabilities, no new privileges, 2 CPUs, 8 GiB memory and swap ceiling, 128 PIDs, five exact mounts, and exact owned-container cleanup. No verifier, real SRE task, model server, or benchmark score is part of this diagnostic.

CPU verification: `/home/kd/anaconda3/bin/python3.12 -m unittest openscience_workstation_lab/tests/test_native_cli_fake_v11.py -q` passed **14/14**. The added tests use the archived v9 request sequence and reject wrong ordering, model IDs, and missing/non-bash offers. The direct CLI path without `--execute` exits before Docker.

The parent's proposed bounded command, resource lease, and success criteria are in `configs/openscience_native_fake_v11_proposal.json` and `configs/openscience_native_fake_v11_lease_manifest_candidate.json`. Independent source and test review, live resource reconciliation, and exact-byte parent admission are required before any Docker run. Actual native shell completion remains unverified.

Frozen SHA256:

| Artifact | SHA256 |
| --- | --- |
| `tests/native_cli_fake_v11.py` | `2da598bb29b190c695c43bb87083109f8fffc47867ae376e906e4f8bdbf77f62` |
| `tests/test_native_cli_fake_v11.py` | `5d5e139ee88003f990bc5e541f334c0eb5cb460d1951d53cc12393099d900da1` |
| `configs/openscience_native_fake_v11_proposal.json` | `c526360409699f8c437da6355abc7163a2c7018276c3726d206003de173f472f` |
| `configs/openscience_native_fake_v11_lease_manifest_candidate.json` | `6b7788de12b41a8f7216fec999a95601eebb8c9f416440bff143dc5e199f4284` |
