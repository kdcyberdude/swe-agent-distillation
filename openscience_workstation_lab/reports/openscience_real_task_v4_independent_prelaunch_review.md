# OPENSCIENCEREALTASKV4 independent prelaunch review

**Verdict: FAIL launch admission.** The isolated container and existing-verifier path pass narrow CPU checks, but this frozen package does not bind its live requests to the exact QAT service or an executable one-slot resource lease. Do not launch it against an arbitrary listener at port 8023.

The frozen adapter SHA256 is `1042c1afc7755b0ee20b2b860dc46ab51105c62c438def1ca8e8882d1828b2e7`; proposal SHA256 is `36f773df5f3579ec953b3e6f1bdaeefe66face0de38d03226dd4609b35ab46bb`. The six CPU tests pass, and dry-run resolves canonical #9 `fastapi_14492`, the selected local checkpoint path, the 65,536 total context declaration, 2,048 output cap, and existing grader version. The v11 fake-provider terminal audit proves one native `bash` tool and tool-result round trip in an isolated container, not this real Gemma service or task.

**Blocker 1: no live service identity binding.** `main()` accepts an archived NATURAL12 `server_config.json` if its argv merely contains the expected model path, alias, port and context strings. `run()` does not attest the current service unit invocation, worker/checkpoint provenance, lease owner, or port PID. Guest readiness only asks `/v1/models` for a matching alias. Another local service with that alias could therefore receive the episode while the saved record labels it as the exact Gemma QAT checkpoint. The report expressly says the parent must attest identity separately, but no pinned attestation/launch artifact or exact command accompanies this candidate. A fresh parent-owned service proof and a narrow runtime gate are needed before task execution.

**Blocker 2: no executable one-slot lease.** The candidate's `resource_request` is descriptive and lacks the `gpu_uuids`, `ports`, `cpu_threads`, `artifact_root`, memory, disk and timeout keys required by the existing `lease_run.py` schema. The adapter itself checks only `GRPO_LAB_BOUNDED_DOCKER=1` before `run()`; it does not verify an active exact Docker-slot lease or a live-service dependency. A CPU fault injection mocked out `run()` and the source gate (to avoid Docker), set that environment variable, and observed `main()` call `run()` with no lease or service check. The parent can repair this with a separate immutable shared-lease manifest using `docker_slots=1`, no duplicate GPU allocation, an exact `uses_live_service` dependency, a bounded unit cap, and a pre/post live-QAT attestation. The wrapper should consume or verify that proof before its first Docker launch. Reserve service and task together so the service cannot expire during the 2,400-second bootstrap plus actor and verifier.

The inspected actor command has network disabled, capabilities dropped, no new privileges, 2 CPUs, 8 GiB RAM and swap bound, 128 PIDs, and seven specified bind mounts. `validate_inspect()` rejects mount, image, marker, environment, and limit drift. A timed-out ambiguous Docker launch records `unresolved_container`; `reconcile_attempt()` removes only a fully inspected matching ID. The code removes the acting container before collecting the patch and invoking `benchmarks/run_one.py:verify`; verifier launch gets an ownership marker and unresolved inspection is recorded. These are source/CPU findings. The live image, container, task reset, verifier and postmortem cleanup have not been tested by this candidate.

```text
/home/kd/anaconda3/bin/python3.12 -m unittest openscience_workstation_lab.tests.test_run_one_openscience_v4 -v
Ran 6 tests in 0.021s — OK

/home/kd/anaconda3/bin/python3.12 openscience_workstation_lab/adapters/run_one_openscience_v4.py --output-dir openscience_workstation_lab/experiments/OPENSCIENCEREALTASKV4 --server-config grpo_workstation_lab/experiments/VLLM30V2NATURAL12/server_config.json
exit 0; dry_run=true; no output directory created
```

Smallest repair: freeze an executable one-slot manifest and parent-controlled exact live service attestation, reject stale/mismatched service identities before the first Docker operation, add CPU negative tests for both absent lease and alias-matched wrong service, then re-review. No GPU, Docker, model, actor or verifier was launched by this review.
