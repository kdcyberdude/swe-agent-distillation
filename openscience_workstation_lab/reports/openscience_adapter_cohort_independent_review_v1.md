# OpenScience cohort and adapter independent CPU review v1

**Verdict:** **PASS** for the frozen first-24 selection and the 12 actual saved Agentic-27B verifier failures. **PASS** only for a prospective, non-executing adapter seam with fake collaborators. **FAIL** for admitting a real OpenScience episode or for calling the tests a qualified harness contract. No runtime, Docker, model, GPU, or benchmark episode was run in this review.

## Frozen cohort audit

`cohorts_v1.json` SHA-256 `799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9` binds `benchmarks/focused_tasks.json` SHA-256 `01e36efb9fbcf9078ccedc987e183e67739eafca426600a77a8eefd9017bdcc2`. Independent parsing showed exactly 48 manifest tasks. `stage_one_24` equals the first 24 manifest instance IDs **in order**, with no duplicate. Every one of the 48 listed `result.json` files exists, has the recorded byte hash, has `status="complete"`, matches its manifest position and recorded model/harness/runner/grader/context fields, and has `verification.resolved` equal to the cohort Boolean. The saved outcomes are **36 resolved and 12 unresolved**; `agentic_failed_ids` equals the exact 12 false outcomes:

`rich_3676`, `rich_3535`, `fastapi_14791`, `rich_3061`, `fastapi_14583`, `fastapi_15023`, `fastapi_14512`, `fastapi_14306`, `fastapi_13713`, `fastapi_14964`, `rich_3486`, `rich_3468`.

The user-recalled 14 failures are not in these 48 saved verifier outcomes. In particular `httpx_3672` is a **resolved** long episode, so elapsed time cannot silently relabel it a failure. The 20-attempt cohort should retain these 12 IDs unless a separately versioned eligibility rule is adopted before observing new outcomes. The selected 24 have 17 baseline resolutions; 15 of their saved Agentic runs took more than the adapter's default 900-second deadline. Those existing rows cannot serve as a matched-deadline OpenScience quality comparison without an explicit censoring/matched-budget analysis or a comparable rerun.

## Source and API audit

The adapter SHA is `404cd2f607aa35f4b6a515e44cd44677e25334c23002b5d0566d23d15fa19805`; tests SHA `d23e142718d1d16af523041b0e4b36a9a818ae58c97a9aa4446faa21c2ec3af1`. Vendor `git rev-parse HEAD` is the pinned `f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58`, with no tracked modifications. The adapter's `--execute` branch explicitly errors, and there is no production transport. It validates a new lab-local output directory, local URL, runtime path/hash, source revision, and frozen cohort before printing a plan. This appropriately prevents the present code from launching a real episode.

The imported `benchmarks/run_one.py` functions and call signatures are real: `load_task(instance_id)`, `start_workspace(task, run_dir)`, `start_telemetry_proxy(upstream, run_dir, metadata)`, `docker_args(workspace, network="none")`, `cli_prompt(task)`, `collect_patch(workspace)`, `verify(task, patch, run_dir)`, `summarize_telemetry(log_path)`, and `stop_telemetry_proxy(process)`. The injected path calls those signatures correctly, and its `verify` call would use the existing fresh-snapshot grader. The acting transport receives the problem prompt and workspace rather than `task["test_patch"]` directly. The proposed config defaults to deny, denies named remote tools, keeps only the local provider, and constructs `--workspace project --format json --auto-approve --delegation off`; the pinned CLI source recognizes these flags. None of this proves the effective runtime permission, tool, or network policy.

### Launch blockers and test limits

1. **No existing-runner bootstrap before the agent.** `run_one.start_workspace` only extracts the snapshot and checks Git HEAD. The existing `bootstrap(container_id, repo, log_path, created_at=...)` installs offline dependencies and commits the baseline. `run_with_qualified_transport` never calls it and does not require a bootstrap receipt from `transport.run`. Its fake harness omits bootstrap entirely. A fake success can therefore reach `collect_patch` and `verify` under setup semantics different from the existing harness.
2. **No qualified `network=none` model route.** The existing telemetry proxy advertises host loopback `http://127.0.0.1:PORT`, while Docker `--network=none` has a different loopback namespace. The fake transport simply claims `network_mode="none"` and returns `http://127.0.0.1:9000/v1` without connecting it to the proxy. A real transport needs an inspected, bounded local relay or another isolation-preserving route and must prove the actual container network mode. The model/telemetry round trip, streaming tool calls, and effective deny policy remain untested.
3. **Timeout and cleanup are delegated, not enforced.** The CLI `--deadline` is passed as an argument, but the adapter has no outer process/container timeout, no checked child-process cleanup receipt, and no actual Docker lifecycle. `transport.close()` is called before verification on the success path, which is good, but the four fake tests cannot prove cleanup of real tool subprocesses or a hung runtime. `start_telemetry_proxy` itself blocks reading the port without an adapter-level startup deadline. The adapter's config/output setup occurs before its `try/finally`; an invalid `container_model_url` or failed config copy can leave a new output directory without a terminal result. `stop_telemetry_proxy` in `finally` is unguarded, so a stop error could prevent `result.json` from being written.
4. **Comparison limits are not yet matched.** The adapter defaults to 900 seconds, 8,192 output tokens per call, 60 model steps, and temperature 0; the saved Agentic baseline rows used 262,144 context, 65,536 output tokens per call, and often far longer episodes. The sixth-harness screen must freeze a common budget/protocol against the corresponding existing Gemma rows, or label comparisons as unmatched. This does not invalidate the 12-failure cohort used for the separate repeated-attempt study.
5. **No runtime or real policy smoke.** The vendor source pin alone does not establish the eventual packaged executable's provenance. The config and `--auto-approve` need an effective-tool inventory, clean home/mount audit, denied-network probe, deterministic local `/v1` tool-call test, and terminal JSONL verification in the actual sandbox image before a task episode.

## Independent command evidence

From `/home/kd/Desktop/proj/gemma_swe`:

```sh
sha256sum openscience_workstation_lab/cohorts_v1.json benchmarks/focused_tasks.json openscience_workstation_lab/adapters/run_one_openscience_v1.py
git -C openscience_workstation_lab/vendor/openscience rev-parse HEAD
python -B -m unittest discover -s openscience_workstation_lab/tests -p 'test_openscience_adapter_v1.py' -v
rg -n '^def (load_task|start_workspace|start_telemetry_proxy|stop_telemetry_proxy|docker_args|cli_prompt|collect_patch|verify|summarize_telemetry|bootstrap|command)\(' benchmarks/run_one.py
```

The four fake tests passed in 0.009 seconds. They test membership/URL rejection, proposed config fields, a mock success path, and mock cleanup after a thrown agent error. `run_one.load_task` emitted a pre-existing unclosed-file `ResourceWarning`; that does not affect the cohort result. The baseline/hash audit was a separate read-only Python parse of all 48 result files, not a fake-test assertion.

**Promotion rule:** keep this as CPU groundwork. Implement and test the real isolated transport and runner bootstrap, pin the actual runtime artifact, prove a local model/tool round trip and cleanup in the existing image, then admit one bounded task under the shared scheduler. FP8 representation qualification is a separate review and must not be inferred from this adapter.
