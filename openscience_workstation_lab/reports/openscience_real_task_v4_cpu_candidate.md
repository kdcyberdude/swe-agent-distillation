# OpenScience real task v4 CPU candidate

**Status:** CPU qualified for independent prelaunch review; no GPU, Docker, actor, or verifier run was launched by this implementation agent. This is an integration smoke, not a 24-task quality measurement or a GRPO context qualification.

The first incident is canonical **#9 `fastapi_14492`**, selected before OpenScience outcomes because it had the shortest completed Agentic baseline duration in the frozen first-24 cohort. The adapter uses the exact local Gemma 4 31B QAT W4A16 checkpoint through the parent-served model alias at `127.0.0.1:8023`. The installed OpenScience runtime and vendor source are pinned through the v11 source gate. The script and six CPU tests are under `adapters/run_one_openscience_v4.py` and `tests/test_run_one_openscience_v4.py`; their exact SHA256 values are in `configs/openscience_real_task_v4_candidate.json`.

The candidate runs the existing `benchmarks/run_one.py` task loader, snapshot reset, offline bootstrap, `cli_prompt`, patch collector, and `verify` without editing them. The acting container has network disabled, all capabilities dropped, no new privileges, 2 CPUs, 8 GiB RAM and swap bound, 128 PIDs, and seven exact mounts. It receives the snapshot workspace, private home, read-only relay/socket/runtime and public setup scripts. It receives neither `data/tasks.jsonl` nor hidden tests, model weights, the host home, or the Docker socket. The native CLI and private bridge run as the numeric host UID/GID. The global OpenScience config sets `sandbox.enabled=false` only inside that outer container, as qualified by native fake-provider v11. The private relay exposes only the model route. The existing verifier is invoked **after** exact actor-container removal; its Docker launch gets only a unique ownership label and keeps the existing grading logic.

The bounded smoke config is 65,536 total server context, 2,048 output tokens per call, three model steps, and a 360-second actor deadline. The bootstrap can take up to 2,400 seconds under the existing bounded wrapper; the parent should reserve one Docker slot over bootstrap, actor, and sequential verifier, with an outer unit cap proposed at 3,600 seconds. The parent alone must inspect live GPU UUIDs, memory, port ownership and the exact QAT serving process, admit the shared lease, and decide whether to use a fresh server configuration. `GRPO_LAB_BOUNDED_DOCKER=1` is required for the existing verifier's CPU/PID/file limits. The supplied NATURAL12 server-config path was used for the CPU dry run; it does **not** assert NATURAL12 is still live.

The script atomically records source snapshots, server config bytes, Docker launch intent, exact inspected name/marker/image/limits/mounts, post-bootstrap Git HEAD, bridge readiness, native events, model-call telemetry, patch hash, verifier result, and cleanup. If Docker launch times out before ownership is clear, it records `unresolved_container` and does not remove by name or proceed to hidden tests. If the existing verifier leaves a container or Docker inspection is ambiguous, it records `verifier_unresolved.json` for parent reconciliation. Only the parent may release a lease after checking those records against live Docker state. A completed OpenScience CLI with no completed bash call and subsequent model request containing a tool result remains an episode but has `protocol_qualified=false`; it cannot satisfy the transport promotion gate.

CPU evidence:

```text
/home/kd/anaconda3/bin/python3.12 -m unittest openscience_workstation_lab.tests.test_run_one_openscience_v4 -v
Ran 6 tests in 0.015s — OK

/home/kd/anaconda3/bin/python3.12 openscience_workstation_lab/adapters/run_one_openscience_v4.py --output-dir openscience_workstation_lab/experiments/OPENSCIENCEREALTASKV4 --server-config grpo_workstation_lab/experiments/VLLM30V2NATURAL12/server_config.json
dry_run=true; #9 fastapi_14492; exact model alias/path in saved server config; no output directory created
```

Unresolved before launch: independent source/ownership review; a live parent-owned QAT server and free shared Docker slot; a fresh parent lease and clean-state admission; actual Gemma tool-call compatibility with native OpenScience; real task outcome; verifier cleanup under real Docker; memory/time telemetry. The 2,048 output limit and three-step cap make this an integration smoke, not a fair full-budget harness comparison or the GRPO 32,768-output case. The server-config check validates saved argv, while live process/checkpoint provenance must be attested separately by the parent.
