# OpenScience native fake v10: isolated shell policy

Status: CPU candidate for independent prelaunch review. The parent has not authorized Docker execution.

## Observed cause

`OPENSCIENCENATIVEFAKEV9/events.jsonl` contains one native `bash` tool use with `state.status="error"`: OpenScience could not enforce bubblewrap or user namespaces inside the existing task container. Its CLI then reported a completed session without writing `fixture-result.json`. Thus the v9 run did reach the fake model and tool parser, but it did **not** complete a shell command.

## Versioned change

The pinned OpenScience source at `vendor/openscience` commit `f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58` resolves sandbox policy from the **global** config, excluding project config (`backend/cli/src/config/config.ts`, `trustedSandboxPolicy`). The isolated environment points `OPENSCIENCE_CONFIG_DIR` to `/agent_home/config`, which is a private bind in the outer Docker container. Its own Harbor adapter at `tooling/harbor/openscience_harbor/agent.py` explicitly uses `"sandbox": {"enabled": false}` for task containers without bubblewrap.

V10 adds that one field only to the per-run private global config. It leaves the outer `docker run` command and strict inspect gate identical to v9: `--network=none`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, 2 CPUs, 8 GiB RAM and swap ceiling, 128 PIDs, five exact mounts, no device request, no host Docker socket or provider credential. The source still requires exact owned-container proof before cleanup. V10 also requires exactly one native `bash` event with `state.status="completed"` before accepting the written 42 result and model tool-result round trip. The new event gate rejects the saved v9 error event.

This disables only OpenScience's **inner** shell sandbox inside the already isolated diagnostic container. It is a security tradeoff: the shell can access everything intentionally mounted inside that container, including private OpenScience config and the local model relay. For real benchmark episodes, retain the same bounded outer container and ensure no verifier files, host secrets, Docker daemon, or unrelated host paths enter those mounts. V10 is a fake-provider diagnostic, not a real task or quantization quality result.

## CPU evidence and execution contract

Command: `/home/kd/anaconda3/bin/python3.12 -m unittest openscience_workstation_lab/tests/test_native_cli_fake_v10.py -v` — 11 tests passed. These include exact Docker inspect fault checks, ambiguous launch cleanup, no-execute inertness, the private global config setting, and rejection of the actual v9 failed event. No GPU, Docker container, model server, or real task was launched by this implementation.

The proposed bounded invocation is in `configs/openscience_native_fake_v10_proposal.json`; the shared lease candidate is in `configs/openscience_native_fake_v10_lease_manifest_candidate.json`. The parent must reconcile current leases and Docker before independent review and any launch. Success requires actual native bash completion, fixture result 42, fake model receiving the tool result, terminal JSONL, and exact owned cleanup. A failure or unresolved container must not be reported as pass.

Frozen SHA256:

| Artifact | SHA256 |
| --- | --- |
| `tests/native_cli_fake_v10.py` | `49072066bd1723519dd465cc3e6cd619ee106d6f4ff014e8071213f852ed193a` |
| `tests/test_native_cli_fake_v10.py` | `b73d05cb12180e644b66429fc997b9c4dccd69a5f3b2064eb3751f49b4fac0e3` |
| `configs/openscience_native_fake_v10_proposal.json` | `c33e19a5b266097d011ec887bbe48a9fb7653698ba8283720574815a023424ba` |
| `configs/openscience_native_fake_v10_lease_manifest_candidate.json` | `dfdddb7f800c832c25d3c81341bcc25be1c9d6900424e013f7ae15389aa0560c` |

Unresolved: The pinned native binary has not yet executed with the new config. The first run may reveal another OpenScience requirement. CPU tests cannot establish runtime containment or successful shell execution.
