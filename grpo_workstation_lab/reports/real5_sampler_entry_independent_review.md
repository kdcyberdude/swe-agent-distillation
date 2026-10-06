# REAL5 entry and sampler binding: independent CPU review

**Verdict:** PASS as two CPU validation scaffolds; **FAIL for live six-attempt rollout, behavior-density, or optimizer admission.** The default entrypoint closes before service access: `capture_gate_witness` is absent, and the installed `ServiceWitness` explicitly reports `resident_weight_identity_verified=False`. No GPU, Docker, HTTP, or model job was launched in this review. `LEARNERSUFFIXV2` was observed active by a read-only `systemctl --user show`; this says nothing about its result.

## Reviewed bytes and commands

| Artifact | SHA256 |
| --- | --- |
| `adapters/real5_live_group_entry_v1.py` | `f695a874cb9dcca40ef09cfdd586f3f96b6956bb28376dfa74e498269576d929` |
| `adapters/live_sampler_binding_v1.py` | `c618f4b02161ba1c5014b3c06cd0b50cf94e3afa5c024ee74a7a1474470c993d` |
| `adapters/group_rollout_real5_v1.py` | `5bc8f6987e99b8b5d70d0560aa0948cc46fe4e67c5e07fe5d967493007124f1a` |
| `adapters/real5_live_witness_v1.py` | `0d749b5e52523a6d9ca5245cdbe384b7dadf872acdebaf2916ceb83f9ee33d96` |
| `adapters/live_sampler_density_capture_v1.py` | `41269a3e2c4b2e4c4a0c763424337137fbc4ac0dd46ab206f3a96ece7d7430c4` |
| `adapters/binary_group_reward_v1.py` | `4151d8d735bb72cb683c25b90e678651a6a006f4970fdd879ed28cb6c9ca6743` |
| `tests/test_real5_live_group_entry_v1.py` | `965c508211ef2cd17edce7418e929ddb28508eb06e7846e9e621db1483ec9a02` |
| `tests/test_live_sampler_binding_v1.py` | `8c530032748f2ade26b13b8286ea843bbec1bc46042255eae6f838084ce788d0` |
| `configs/next_group_selection.json` | `d59c19f223d2b708d3889f2c2cf019787f2ccf93db34c960c9fa36cc80cc8e5b` |

From `/home/kd/Desktop/proj/gemma_swe`:

```text
timeout 90s /home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_real5_live_group_entry_v1.py grpo_workstation_lab/tests/test_binary_group_reward_v1.py
# 13 passed in 0.04s
timeout 90s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p 'test_live_sampler_binding_v1.py' -v
# 7 tests OK in 0.002s (4.6s process wall time)
systemctl --user show grpo-lab-learnersuffixv2.service -p ActiveState -p SubState -p MainPID -p InvocationID
# active/running, MainPID=430923, InvocationID=4340c676a2a045be9ebc8b970968e10b at review time
```

The author reports `reports/real5_live_group_entry_cpu_v1.md` and `reports/live_sampler_binding_cpu_v1.md` accurately label their tests CPU-only. The `REAL5` fake service/collector test verifies wiring, not a real model call.

## Findings

1. **Default live admission is correctly closed.** `real5_live_group_entry_v1.py:111-129` requires a callable capture witness and positive resident-weight identity. Its CLI supplies neither. The installed witness returns `False` at `real5_live_witness_v1.py:146`. The manifest pins five lab files and a server config, checks canonical task #5 (`fastapi_14301`), six-rollout selection, three GPU UUIDs, one Docker slot, and at least 6,120 seconds of remaining lease time. Those checks are useful but do not themselves verify a live lease, weight bytes, or per-request adapter selection.

2. **The injected capture flag is only a startup assertion.** If a future caller supplies a positive `complete_capture_gate_verified` dictionary, `run()` passes straight to `collect()` (`real5_live_group_entry_v1.py:127-135`). Neither the entrypoint nor controller calls `bind_worker_step`/`bind_http_completion`, joins worker receipts to each HTTP call, or checks the flag again after an episode. `group_rollout.validate_episode` checks saved HTTP token IDs/logprobs for *agent* calls, but not independent worker sampler receipts or complete compactor-call chronology (`adapters/group_rollout.py:136-178`). Thus a positive injected flag plus six plausible HTTP captures can still mark a group `complete` without verified behavior-policy probabilities or trainable summary boundaries. A future live gate needs a source-pinned installed hook and an end-of-attempt all-call/failed-call join, with no omissions from the six-attempt denominator. Also pin the versioned sampler/capture integration, runner and verifier revisions in the executable launch record; the present `PINNED_SOURCES` omits them.

3. **The installed vLLM 0.30 ordinary path does provide the assumed metadata, but no hook.** `vllm/v1/worker/gpu_model_runner.py:3664-3671` reads `self.input_batch.sampling_metadata` and passes it to `self.sampler` when `spec_decode_metadata is None`; `sample_tokens` calls `_sample` and later `_bookkeeping_sync` at lines 4601-4602 and 4729-4745. `vllm/v1/worker/gpu_input_batch.py:856-959` builds this `SamplingMetadata`, whose fields are defined in `vllm/v1/sample/metadata.py:15-55`. The `bind_worker_step` signature is therefore plausible for a **prospective** ordinary-path hook. `_bookkeeping_sync` does not receive metadata as an argument, so a hook there must explicitly retain/read the same row's metadata after confirming the token survived discard. Current tests manually construct metadata and sampler output; no installed code calls this helper or transports a worker receipt through engine/frontend processes. The helper also receives request ID, position, committed IDs, effective mode and final native reason from its caller; it cannot attest their live origins on its own.

4. **The CPU sampler joins are useful within their declared scope.** The tests confirm request-row mismatch, discarded token, speculative/async path, repeated-ID score permutation, output-position gap, HTTP identity/status/control drift, missing final token, and unclean terminal reasons fail. `bind_http_completion` compares every final HTTP ID and selected raw score with a position-bound worker step, while `finish_call` accepts only native `stop`/`length`. The neutral-sampler helper only equates raw model and behavior logprob when observed transforms are absent. These checks cannot establish resident checkpoint/adapter identity, exact prompt-ID digest, native engine-output provenance, no omitted sampler rows, or complete compactor capture without the actual integration.

5. **K=6 policy and reward integration remain open.** The controller fixes seeds `2026092900..05`, uses sequential fresh attempt directories, rechecks the snapshot/config, retains one `ServiceWitness` object, rejects service drift and Docker orphans, and records incomplete attempts. However, it checks `model_revision` against `policy_checkpoint` *within each attempt* but does not compare the checkpoint across all six attempts; it compares only grader identity across attempts (`group_rollout_real5_v1.py:136-189`). A stable PID/config is insufficient proof that policy tensors or per-request adapter were immutable. `binary_group_reward_v1.score_group` correctly computes verifier Boolean 1/0, population-standardized advantages, action-weighted original-episode segments, and `update_allowed=False` for all-equal rewards in isolation, but neither entrypoint nor controller invokes it. No learner consumes its weights or enforces a zero-variance optimizer/scheduler/policy-version skip. The predeclared conditional #6 (`rich_3882`) must therefore not trigger from a merely `complete` controller receipt. It requires six valid #5 results and a verified zero-variance group.

6. **The first group is a short pilot.** The frozen #5 selection is 30,720 input plus 2,048 output tokens (32,768 combined). Even a successful live group would not qualify the required 32,768-input plus 32,768-output single-call case or faithful learned-summary training.

**Promotion rule:** retain the CPU PASS, keep live admission CLOSED, and require a reviewed end-to-end worker/engine/HTTP capture, exact resident-weight and per-call adapter evidence, group-wide policy-checkpoint comparison, compaction/action-mask accounting, and a joined binary-reward learner path before a real optimizer launch. No optional partial-test reward is used by these modules.
