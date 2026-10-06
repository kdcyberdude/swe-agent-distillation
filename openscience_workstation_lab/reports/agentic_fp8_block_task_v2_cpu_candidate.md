# AGENTICFP8BLOCKTASK2 CPU candidate

**Author status: ready for independent CPU review; no GPU, Docker, systemd, model service, or task run.** This version repairs the [V1 independent block](agentic_fp8_block_task_v1_independent_prelaunch_review.md) without editing V1.

The new [adapter](../adapters/agentic_fp8_block_task_v2.py), [proposal](../configs/agentic_fp8_block_task_v2_proposal.json), [candidate manifest](../experiments/AGENTICFP8BLOCKTASK2/candidate_manifest.json), [tests](../tests/test_agentic_fp8_block_task_v2.py), and [machine receipt](../experiments/AGENTICFP8BLOCKTASK2/cpu_candidate_receipt.json) keep Agentic-27B revision `2173ae2effcf4237ac75bb802ad150fba2e447f2`, task #9 `fastapi_14492`, the mini-SWE harness/verifier, 262,144 context, 65,536-token per-call output cap, default sampling and unlimited steps within the 900-second safety deadline. PP3 remains on RTX4090 physical GPUs 2/3/4, port 8036, with the same declared CPU/RAM/VRAM/Docker/disk limits. Output, service unit and lease ID use isolated `AGENTICFP8BLOCKTASK2` paths. The proposal and manifest are byte-identical (SHA-256 `92313d439ad24527433b937c226cb9935b3f5c5bb5e09f68c5886569813368e5`). Adapter SHA-256 is `6b7b10d25ff25c3119f33d7a4ea5b54b608d46bf380fb1923a533308bedc938d`; tests SHA-256 is `b456690ce62a814ff5b338d0130aadcc80d3537f055a5f97792bea8ad602974a`. All 36 pinned source files currently match, including TASK4's actual server log and vLLM's backend argument/configuration route.

The V1 live gate could accept and mislabel a mixed Marlin/Triton run. Installed vLLM writes its selected-kernel message with `scope="global"`, so that message alone only covers global rank zero. V2 adds `--linear-backend triton`: the pinned installed source maps that setting to `TritonFp8BlockScaledMMKernel` in the FP8-block kernel list and applies the backend filter before choosing a kernel for each layer. The live log gate additionally rejects **every** observed non-Triton selection, including all-Marlin and mixed Marlin cases. It compares each PP worker's **full per-type quantized-layer summary** against the pinned TASK4 log after replacing `fp8_per_channel_static` with `fp8_per_block_static`; this includes GDN `in_proj_ba`, vision, and exact 210/215/209 totals. A missing/mismatched PP summary fails before the task runner. If Triton cannot execute some model layer, the model load should fail or the live gate should reject the run; no task outcome is claimed.

CPU verification:

```text
CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_block_task_v2 -q
# Ran 4 tests: OK
CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_block_task_v2.py --dry-run
# exact isolated command and resource request printed
CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_block_task_v2.py --execute
# RuntimeError: Independent task review pending; no artifact/service spawned
```

The tests include a valid Triton case, repeated Triton selection, all-Marlin, mixed Triton/Marlin, Cutlass under a forced-Triton backend, mixed Triton/Cutlass, unknown kernel, missing GDN summary, changed PP count, changed module count and per-channel granularity. The 900-second external deadline, 1,500-second owned service limit, 2 GiB GPU reserve and source/lease checks are inherited from V1. The parent must reconcile current resources and admit only after a separate evaluator has reviewed these exact bytes. A successful dry-run does not establish live compatibility, quality, stored size reduction, or a 24-task pass rate; the first bounded load/task diagnostic remains necessary.
