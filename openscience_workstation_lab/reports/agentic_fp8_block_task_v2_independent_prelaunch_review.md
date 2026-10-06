# AGENTICFP8BLOCKTASK2 independent CPU prelaunch review

**Decision: APPROVED_AGENTICFP8BLOCKTASK2 for one bounded task-#9 diagnostic, subject to fresh parent resource admission and exact-byte rehash.** This is approval to test whether the installed backend can load and run the proposed online FP8-block representation, not a finding that it works or improves solve rate. I launched no GPU, Docker container, systemd unit, model service, or task process and edited no implementation file.

## Frozen bytes and CPU evidence

| File | SHA-256 |
| --- | --- |
| `adapters/agentic_fp8_block_task_v2.py` | `6b7b10d25ff25c3119f33d7a4ea5b54b608d46bf380fb1923a533308bedc938d` |
| `configs/agentic_fp8_block_task_v2_proposal.json` | `92313d439ad24527433b937c226cb9935b3f5c5bb5e09f68c5886569813368e5` |
| `experiments/AGENTICFP8BLOCKTASK2/candidate_manifest.json` | `92313d439ad24527433b937c226cb9935b3f5c5bb5e09f68c5886569813368e5` |
| `tests/test_agentic_fp8_block_task_v2.py` | `b456690ce62a814ff5b338d0130aadcc80d3537f055a5f97792bea8ad602974a` |
| `experiments/AGENTICFP8BLOCKTASK2/cpu_candidate_receipt.json` | `d49e020d555b712dfcceca7c107f51cde08582a8039fca5c6e0449d168420408` |

The proposal and candidate manifest are byte-identical. I independently rehashed **36/36** adapter source pins, including installed vLLM dispatch/kernel code, TASK4's result and server log, model config/index/template/tokenizer, task snapshot and manifest, mini-SWE runner, and saved BF16 result; no mismatch. The CPU candidate receipt's adapter/config/manifest/test hashes match the current bytes. Model metadata and all twelve indexed shard metadata receipts identify local Agentic-27B revision `2173ae2effcf4237ac75bb802ad150fba2e447f2`; this is revision/file-presence evidence, not a fresh full hash of all weight bytes.

I reran these CUDA-hidden checks:

```text
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_block_task_v2 -v
# 4/4 passed
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_block_task_v2.py --dry-run
# exit 0; exact task/server/runner/resource request
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_block_task_v2.py --execute
# expected RuntimeError: Independent task review pending; no episode/server/receipt appeared
```

In an independent synthetic-log injection, a pure Triton selection with all three copied-and-converted TASK4 summaries passed with counts **210/215/209**. Appending Marlin or Cutlass to a Triton log failed; changing PP2's layer count or one GDN `in_proj_ba` type failed. These are gate tests, not observed V2 runtime selections.

## Kernel and task contract

The installed vLLM `Fp8PerBlockOnlineLinearMethod` constructs static 128×128 E4M3 weight blocks and dynamic 1×128 activation groups. Its selected `TritonFp8BlockScaledMMKernel` uses `w8a8_triton_block_scaled_mm_func` and the block kernel's input path quantizes activations. Source tracing confirms `--linear-backend triton` reaches `KernelConfig.linear_backend` and filters the CUDA FP8-block kernel list to its sole Triton class before selection. The generic filter may fall back to automatic selection when a layer type has no kernel for the requested backend, but this installed CUDA FP8-block list **does** contain Triton; `Fp8PerBlockOnlineLinearMethod.create_weights()` passes no explicit forced kernel. A real load must still prove the class is supported and its operator executes on RTX4090. The startup log's `Selected ...` message has global `info_once` scope, so it is not a per-module runtime trace by itself. The adapter combines source-backed forced selection with a live reject-on-any-observed-non-Triton rule and exact per-type quantized-layer summaries from all three PP workers before starting the runner. It rejects all-Marlin, mixed Marlin/Triton, Cutlass, unknown selection, missing PP worker and missing/altered GDN or vision summary. This repairs the V1 mixed-kernel mislabeling counterexample. The GDN source says `ba_proj` lacks blockwise FP8 support; that remains a live-load compatibility risk. A failed load is a valid diagnostic result, not evidence of task failure.

The frozen task is canonical **#9 `fastapi_14492`** in the original first 24. It uses the existing local Agentic-27B checkpoint, mini-SWE-agent, `benchmarks/run_one.py`, task reset and verifier, 262,144 configured context, 65,536 maximum output tokens per model call, no explicit step/tool timeout or temperature/top-p/seed overrides, and isolated alias/output paths. The same task was a verified resolution under TASK4's per-channel FP8 run and the saved BF16 attempt. The 900-second episode cap is an operational safety censor; the historical BF16 record has no matched wall cap or documented equivalent serving/GPU setup. Any timeout must be reported as censored, not as a verified model failure. Online FP8 conversion preserves the 50.96-GiB stored BF16 checkpoint; no smaller disk checkpoint is produced by this arm.

The manifest requests only physical RTX4090 GPUs 2/3/4, exact three UUIDs, localhost port 8036, eight CPU threads, 64-GiB estimated plus 32-GiB reserved host RAM, one Docker slot, per-GPU 21.5-GiB estimated peak plus 2-GiB reserve, 100-GiB minimum free disk plus 4-GiB output quota, 1,500-second owned unit plus 90-second stop cap. The adapter checks a matching active lease, selected GPU free memory, its cgroup swap counter, server OOM/resource monitor, and one-shot output paths. It limits Docker cleanup to containers with mounts inside this episode directory and the expected image/name; preexisting matching containers fail before launch. Parent must rehash these exact reviewed adapter/config/manifest bytes when activating the review, reconcile competing jobs and unrelated GPU6 work immediately before the lease, and prove unit, GPU, port, owned container and shared lease cleanup afterward. The adapter's own `SOURCE_PINS` do not include its mutable entry script, so the parent exact-byte admission check is material.

This approval is for **one** bounded load/task/verifier diagnostic. The 24-task quantization comparison, repeated failures, runtime memory/performance, actual PP kernel evidence, and any accuracy ranking remain unmeasured.
