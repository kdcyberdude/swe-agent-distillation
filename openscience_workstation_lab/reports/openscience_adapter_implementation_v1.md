# OpenScience adapter implementation v1

2026-09-29. CPU/source implementation only. No OpenScience package installation,
Docker container, model call, telemetry proxy, benchmark episode, or GPU work ran.

## Added contract

`adapters/run_one_openscience_v1.py` validates the exact frozen cohort and
manifest hashes, task membership in the original first 24, pinned vendor Git
commit, lab-local executable SHA256, local loopback model endpoint, server
configuration JSON, episode limits, and a new lab-local output directory before
any harness action. Its CLI prints this plan. `--execute` fails before Docker.

The adapter constructs a single local-provider OpenScience configuration with
default-deny permissions, explicit remote/delegation tool denials, a model-step
limit, and no MCPs/plugins/LSP/formatter. It constructs a scrubbed container
environment and `openscience run --workspace project --format json
--auto-approve --delegation off --deadline ...` arguments. It rejects seed and
nondefault temperature/top-p because the pinned CLI has no verified sampler
interface. These are source-backed proposed settings, not an effective-policy
smoke result.

`run_with_qualified_transport` is the narrow integration seam. An injected
transport claiming Docker `network=none` receives only the extracted workspace,
problem prompt, local telemetry URL, config path, explicit environment, and CLI
arguments. The existing `run_one.py` supplies `start_workspace`,
`start_telemetry_proxy`, `docker_args`, `cli_prompt`, `collect_patch`, `verify`,
and `summarize_telemetry`. The agent is closed before patch capture and the
existing fresh-snapshot verifier gets the hidden test patch. The acting
transport never receives that patch. The adapter archives the config hash,
server config when provided, JSONL events supplied by the transport, patch hash,
OpenScience `done` event, verifier outcome, telemetry summary, elapsed time, and
cleanup result. Failures record an error and attempt agent/telemetry cleanup.

## Required qualification before a real episode

There is no production transport in v1. The current benchmark CLI path uses
`--network=host`; with OpenScience's `bash` tool, permission denials alone cannot
prevent arbitrary network access. A reviewed transport must give the agent
container `--network=none` while forwarding only its local OpenAI-compatible
requests to the host telemetry proxy. It must mount only the workspace, the
isolated runtime, and private per-episode config/data, never host home, secrets,
task manifest/hidden tests, model weights, results, or Docker socket. It must
run bootstrap and OpenScience inside the task container, enforce the outer
deadline, save raw JSONL, terminate child processes, and report exact cleanup.
The current adapter intentionally has no executable Docker path for that
unqualified interface.

After parent-authorized lab-local runtime installation, verify the package's
source provenance and execution in `gemma-swe-sandbox:public`; then run a CPU
fake `/v1` protocol gate for tool calls, JSONL completion, denied tools, step
limits, effective config, project instruction/skill loading, and sampler
behavior. A model/server/tool-call smoke is also necessary. No measured
OpenScience resolution or reliability result exists yet.

## CPU verification

`python -B -m unittest discover -s openscience_workstation_lab/tests -p
'test_openscience_adapter_v1.py' -v` passed 4 tests. They cover frozen cohort
membership, URL rejection, denied-tool config and scrubbed environment, the
reuse of the benchmark reset/telemetry/patch/verifier interfaces with a fake
transport, absence of `test_patch` from acting inputs, and error cleanup. The
test emits a `ResourceWarning` from the pre-existing `run_one.load_task` early
return; this adapter does not edit that shared runner.
