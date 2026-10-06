# QATSERVICEV3 independent prelaunch review

**Verdict: BLOCK the V3 GPU launch.** The CPU candidate repairs the observed V2 worker-environment and stop-identity failures, but its promotion loop can still terminate at the exact transition from compilation to a ready listener. I reproduced that failure without launching a GPU, Docker container, systemd unit, or model request. The promotion code is source-pinned by the parent plan, so repair it in a new versioned one-shot candidate and independently review that candidate before spending another three-RTX5090 service lease.

## Scope and frozen bindings

I read the project and lab `AGENTS.md`, lab goal/status/plan, V2 terminal and recovery reviews, V3 candidate report, manifest, plan, source and tests. This is an **evaluation-only** zero-adapter service; rank 32 is serving capacity, not evidence of an adapter update or GRPO behavior probabilities. The service command binds the existing local `models/gemma-4-31b-it-qat-w4a16-ct` to vLLM 0.30, PP3 on physical RTX5090 GPUs 0/1/5, localhost port 8023, `--max-model-len 65536`, and `--max-lora-rank 32`. The 32,768-input plus 32,768-output case is configured as a ceiling but remains untested. The V3 manifest requests a 7,200-second bounded lease, no Docker slots, and distinct telemetry/promotion support units. The parent plan and manifest agree, and the V3 artifact directory is private. The preflight receipt is bound to the local weight file's recorded digest and current file identity; this review did not rehash the 23-GB weight file.

I independently checked **10/10 parent-plan source hashes** and **35/35 launcher source/model pins** against the local files. The V3 promotion hash was `7315437f30a4935183ab2a4a23b31a6f6b0a90285ddd51db8b959f586f67c677`; the parent-support hash was `644a95b9d979f3de864ee5790c82243a5013206d624ff6ba5c72ab165aa121e4`; the manifest hash was `83b329f1307f7598e65efaa830e2144c8cf477264a2427a55f03b497e1ce0af1`. The recorded full-weight preflight hash `cedf102a42a59e63d73fbe9db6075ccc1173218acb825078f7cb62ebefc7f843` matches the V2 receipt bytes, not a fresh scan.

## Passing CPU evidence

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qatservicev3_eval_v1 -v` passed **7/7 tests**. Separate CUDA-hidden `--dry-run` checks passed for the launcher, attestor, promoter, telemetry and parent helper; a fake dormant-unit parent preflight passed the frozen plan and source pins. These checks do not demonstrate a live model load or request.

The attestor's main-process-only initial-environment requirement matches the observed V2 PP worker exec semantics. Its per-PID evaluation-scope receipts and the pinned witness still require exact activation/import/resident receipts, invocation, cgroup, workers, listener, selected resident bytes and zero prior requests. The strict GRPO capture variable is absent by design for this evaluation service. The parent helper binds the returned launch invocation to the lease and live PID/start/cgroup, permits the observed Python-prefixed vLLM exec argv, and uses `pidfd_open` plus a start-tick recheck to signal only the owned process. CPU fault tests and an independent fake-ops injection rejected returned A/current B and timeout/current B without claiming an owner or signaling B; terminal blank InvocationID was accepted only with inactive/failed state, MainPID 0, original PID gone and empty original cgroup. V3 TMP ownership and inode checks are present, but actual post-stop TMP and resource reconciliation remain live gates.

## Blocking promotion race

In [`qatservicev3_promote.py`](../orchestration/qatservicev3_promote.py), `pending_compilation()` returns true for the exact missing-listener error **only when a second `/proc/net/tcp` read counts zero listeners**. The catch block breaks after three identical errors if that second read sees a listener and resident/config files are ready. A listener can open between the witness's first read and the subsequent count. The third attempt then reports the same no-listener error as the first two, yet `pending_compilation()` becomes false; the loop writes a create-only `promotion_failure.json` before making a fourth attempt against the now-ready service. This is the same failure class that consumed the V2 attempt, despite the intended 300-second compile allowance.

I fault-injected `one_attempt()` to raise the exact witness `ValueError` three times and return `{"status":"promoted"}` on the fourth; `listener_count()` returned `0, 0, 1`, with ready files true and sleep mocked. Running `promote.main()` produced:

```text
RuntimeError: QAT service promotion failed: ValueError: expected exactly one 127.0.0.1:8023 LISTEN socket
attempts: 3
failure receipt: status=failed; last_errors=the same exact missing-listener error three times
fourth attempt would succeed: true
```

The existing test covers a steady zero-listener wait, but not the zero-to-one transition between those two observations. This defect is deterministic under the injected schedule and can cause a false failed promotion even when the service becomes ready within the stated cap.

## Required next gate

Make the exact missing-listener error continue to the next witness attempt while the listener count is zero **or one**, within the existing 300-second cap; then the next witness can either attest the owned listener or reject a foreign listener. Preserve fail-closed behavior for duplicate listeners (count at least two) and unrelated repeated deterministic errors. Add the `0, 0, 1, then success` transition test and retain create-only failure/promotion receipts. Since the parent plan pins V3 bytes and the V3 artifact is one-shot, use a new versioned service candidate and independent CPU prelaunch review. Only then should the parent perform fresh resource admission and authorize a bounded live service. A live promotion alone would still not establish the OpenScience task/verifier result or the primary GRPO training cycle.
