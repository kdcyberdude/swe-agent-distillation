# NATURAL17: complete bash action gate repair

**Status:** frozen CPU candidate, no GPU/Docker/service/lease launched. The [NATURAL16 independent review](natural16_independent_prelaunch_review_v1.md) blocked live admission because `{"command":"   "}` passed the declared complete-action gate. NATURAL16 remains untouched. The [NATURAL17 proposal](../experiments/VLLM30V2NATURAL17/proposal.json) SHA256 `735c0699eae94b367ee474096a3e5e0943f323bb8ceece9e052ddd513efd8eb7` pins the versioned package for a fresh independent review.

The one functional change checks `command.strip()` after parsing exactly one bash tool call. Empty, spaces-only, escaped tab/newline-only, malformed JSON, an array instead of an object, and a non-string command fail; a padded real command remains accepted. Both actor and post witness use this gate. This directly closes the reviewer’s executable counterexample without changing vLLM's strict V2 native/worker/HTTP behavior-score join, all-token positions, or terminal finish checks.

NATURAL17 retains NATURAL16’s create-only `0600` actor terminal receipt under production umask `0002`, all-PP post witness, exact frozen 1,302-ID task #5 (`fastapi_14301`) first prompt, original 1,024-token request cap, neutral sampler, local packed Gemma QAT checkpoint, PP3 GPUs 0/1/5, no loaded adapter with rank-32 serving capacity, disabled async scheduling, 65,536 configured model context, and the 32,768-input/32,768-output ceilings. The short action is diagnostic and does not test the combined ceiling. The prospective bound remains 900 seconds active, 90 seconds stop, 10 seconds reconciliation, one actor with no retry and no Docker slot. Actual resource admission belongs to the parent after review.

CPU evidence:

- `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural17_action_v1 -q`: six tests passed, including the whitespace and malformed-argument cases and the production-umask private receipt test.
- `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural17_resident_launcher_v1.py --dry-run`: passed exact source/checkpoint/argv preflight.
- `CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural17_parent_launch_v1.py --dry-run`: passed the parent control preflight.

No live complete action, K=6 verifier-binary group, learner replay/update, compaction cycle, or 65,536-token stress result is claimed. The earlier NATURAL15 post witness remains failed; NATURAL17 must pass its own all-PP post witness before the next replay gate.
