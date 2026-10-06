# Agentic-27B FP8 channel serving qualification v1

**State:** CPU contract complete; v1 remains blocked and v2 is pending independent review. No vLLM server, GPU allocation, quantization conversion, or model generation was run by this work.

## Frozen proposal

The versioned [manifest](../experiments/AGENTICFP8CHANNEL0/manifest.json) invokes the [probe wrapper](../adapters/agentic_fp8_channel_probe_v1.py) through the shared GRPO `lease_run.py` path. It requests only GPU UUIDs for physical 2/3/4, port 8030, no Docker, zero swap from `lease_run.py`, 900 seconds maximum, and 2 GiB free VRAM reserve per card. The installed vLLM 0.30 executable would serve the exact local `models/agentic-27b` revision `2173ae2effcf4237ac75bb802ad150fba2e447f2` with online `fp8_per_channel`, PP3, full 262144 context, one sequence, memory utilization 0.85, the original `qwen3_xml` tool and `qwen3` reasoning parsers, and thinking enabled. The wrapper sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=2,3,4`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`.

If independently admitted after measured FP8 evidence, the wrapper waits for its exact shared lease, records per-GPU free/used/total memory and compute PIDs in JSONL, aborts below 2 GiB free, limits readiness to 840 seconds, sends one deterministic OpenAI chat request (`temperature=0`, `top_p=1`, `max_tokens=16`, auto tool choice), saves the full response and server log, and terminates its own vLLM process group. The parent can stop **only** this owned unit with `benchmarks/.venv/bin/python grpo_workstation_lab/orchestration/reconcile.py --stop AGENTICFP8CHANNEL0`; the shared launcher uses `KillMode=control-group`, `Restart=no`, `RuntimeMaxSec=900`, and `MemorySwapMax=0`. Its `code_snapshot` copies the manifest and wrapper at launch. No command should be launched from this blocked manifest.

## Admission decision

Historical BF16 ranks loaded 18.24, 18.96, and **20.59 GiB** on 5090s. Each 4090 has 24,564 MiB total; 0.85 utilization budgets about 20.4 GiB, while a 2 GiB reserve requires measured free memory throughout startup and generation. No FP8 per-rank peak or full-context KV allocation has been measured. The smaller FP8 linear weights are only a hypothesis; they do not establish the minimum free memory of a 4090 run. Therefore 4090 admission remains `blocked_unmeasured_4090_fp8_peak`. The manifest's 21 GiB lease estimate is provisional and is **not** a capacity claim; wrapper execution refuses this admission state before starting any process.

The proposed alternative is a separately parent-leased probe on free 5090s 0/1/5, after GRPO releases those UUIDs, with the same source, context, parser, sampler and bounded telemetry. Historical BF16 load leaves more space under 0.85 on those cards, but an FP8 5090 load and its full-context capacity are still unverified. A successful 16-token probe would only qualify load and API/tool formatting; a longer-context gate is needed before any 24-task comparison.

## CPU verification and source identity

`benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_channel_probe_v1 -v` passed six tests. `--dry-run` produced the exact shared `lease_run.py` command, expected unit and blocked state. Tests checked source and manifest drift failure, shared lease conflict rejection, no GPU 6 or unrelated port, the frozen deterministic request, and that blocked execution never calls `Popen`. All checks are CPU only; GPU and vLLM runtime behavior remain unverified.

SHA256 of new files at review:

| File | SHA256 |
| --- | --- |
| `adapters/agentic_fp8_channel_probe_v1.py` | `108708164dc3c49fb02d60c73e39ba9ab2f53402abe3a600817b10465dc8c04b` |
| `experiments/AGENTICFP8CHANNEL0/manifest.json` | `20ac35f0e4fe3d03d5c334ae2e141d4beb577fff24189dd6a7791be1b138342c` |
| `tests/test_agentic_fp8_channel_probe_v1.py` | `c2df3508d0f28b583da07841576004b2a4d2d2992a70c274379c58804f04bb4d` |

The wrapper pins SHA256 of the cohort `799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9`, model config `0e9804c6f1769cf862cbf29cf2f492dc1718c561ea84fa7905f1ec604d02e04a`, safetensors index `a600c6626eb1eb653a3f078ab3dd1c7a8fab2e71185c7ef3aa923a39aaa637be`, generation config `a4cef85934ea1fdcb207944dbc6eee70dbbf16806874428556ae33023336c0a4`, tokenizer config `792fa3f0cb88b111e54ef3134c873531008c4df471d108da17903426e308aa7b`, and chat template `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`. It also pins local revision metadata, vLLM executable, installed quantization/CUDA/Qwen3.5/API source files, and shared lease/reconcile source; their exact hashes are in `PINNED` and emitted by dry-run. The index and per-shard revision metadata are checked, but 54.7 billion tensor bytes were not rehashed; full shard integrity is unverified.

## v2 candidate after admission reassessment

The historical 20.59 GiB BF16 figure is a **model load allocation**, not an FP8 peak bound. The installed vLLM 0.30 source creates online FP8 linear weights on `meta`, materializes and quantizes them layer by layer during loading, and logs a peak after loading (`online/fp8.py`, `base_loader.py`). This source does not establish an inevitable full-model BF16 plus FP8 double residency. It also does not prove every transient stays below a 4090's limit. A bounded probe can measure that uncertainty.

The new [AGENTICFP8CHANNEL1 manifest](../experiments/AGENTICFP8CHANNEL1/manifest.json) and [v2 wrapper](../adapters/agentic_fp8_channel_probe_v2.py) are a conservative **candidate for independent review**, on GPU 2/3/4 and port 8031. The lease estimates 21 GiB per GPU plus 2 GiB reserve. At the earlier observed roughly 24,066 MiB free per 4090, that leaves about 0.5 GiB above the lease threshold, so live free memory must be rechecked by the shared launcher and wrapper. The estimate is deliberately near the BF16 rank maximum and is not a measured FP8 peak. If loading exceeds it, the live 2 GiB free check, OOM log detection, or vLLM exit stops the probe. A transient spike between 2-second samples can still trigger a CUDA OOM before the monitor sees it; the outcome must be recorded as failed, not promoted.

The v2 wrapper requires `approved_after_independent_review` plus an approval artifact under this lab's reports with a matching SHA256 and `APPROVED_AGENTICFP8CHANNEL1` marker. Current admission is `candidate_pending_independent_review`, so `--execute` stops before any GPU process. It uses the same exact source/model revision gates, full 262144 context, PP3, `fp8_per_channel`, one sequence, 0.85 utilization, parser/template, offline environment, shared exclusive UUID/port lease, zero swap, 900-second unit ceiling, 840-second readiness limit, one 10-second HTTP request, and no retries. It records complete server logs, GPU telemetry with compute PIDs, full OpenAI response, usage and prompt/output token IDs. `return_token_ids` is supported by the installed chat protocol source. The probe is only a short serving qualification; long-context admission remains separate. Online FP8 shrinks resident linear weights; it **does not shrink the unchanged BF16 checkpoint on disk**.

The shared GRPO snapshot scanner misses imports from this lab's adapter directory. Before any GPU child starts, v2 therefore creates `source_snapshot_v2/` exactly once with immutable copies of its manifest, v2 entry, and imported v1 helper, plus a SHA256 receipt. It refuses a second use of the same candidate ID. `probe_result.json` is created for prelaunch and `Popen` failures, and immediately after a successful `Popen` for the running state; it is updated before and after cleanup. A SIGTERM handler records an owned-unit stop as a failure and still attempts process-group cleanup. SIGKILL or a filesystem write failure can defeat an in-process receipt; the shared unit log and lease remain the fallback evidence. The probe's internal timing leaves margin before the 900-second systemd ceiling.

The CPU dry-run of v2 passed. Both versions together passed 14 unit tests, including candidate source and manifest drift, exact resource and status pins, lease command/unit, pending-review refusal and terminal receipt, immutable helper snapshot, cleanup failure receipt, shared lease conflict, reserve breach, frozen request, and no GPU 6/unrelated port. No GPU launch was performed. Exact v2 hashes:

| File | SHA256 |
| --- | --- |
| `adapters/agentic_fp8_channel_probe_v2.py` | `b1833a63d7279467afee7b541bd89a3180e8654cf8b04fc1ef2201b5cc1757ef` |
| `experiments/AGENTICFP8CHANNEL1/manifest.json` | `e10419b9c6c999cc68c4d8420df25076e8ff9dcac58d3a4e0dfd9b1354715dec` |
| `tests/test_agentic_fp8_channel_probe_v2.py` | `e05d9f7976fc74e9409ec669cbe3bcc966924898ef906a497fc60ff8241f960e` |

Additional pinned installed source hashes: online FP8 `9a85ec701ae187898af9c65a3ce17ad0c3d5d741e60eb8f8c61ef48b036ac4a6`, model loader `5291c330c4ed5634a9ea1d535364c26162b60251aa2af03fd409b88c34d836e2`, chat protocol `51fb06a943201ffdc0a0bbae44b79a996bdd6ae3373593a67666868d996451b2`, chat serving `ea1f76074a9587c8054f54d30a6ba748b6a5fc4d90dd82c801504505c1da1f92`, and imported v1 wrapper `108708164dc3c49fb02d60c73e39ba9ab2f53402abe3a600817b10465dc8c04b`.
