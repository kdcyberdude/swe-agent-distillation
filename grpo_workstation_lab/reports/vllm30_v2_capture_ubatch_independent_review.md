# vLLM V2 default microbatch guard: independent CPU review

**Verdict:** PASS the narrow default-path guard repair and retained request-ID join. **FAIL overall isolated natural-call preflight:** no activation and resident-policy witness or complete live worker/native/HTTP receipt exists. This review used CPU reads/tests only; no GPU, Docker, service, or package was changed.

## Exact evidence

| Artifact | SHA256 |
| --- | --- |
| `adapters/vllm30_v2_capture_tap_v1.py` | `c4c28bf740a62a68f3e3c309d111ba3eb5b90f736634a3d7b89da33b51a47057` |
| `tests/test_vllm30_v2_capture_tap_v1.py` | `e3950ba90a4856a1d1b731ce6e5b9d36da9a6a54d0dc02a06bec5287b55151b8` |
| `adapters/vllm30_v2_capture_patch_v1.py` | `f12b7924e3789ef7390ac83e1d39f04e0eda7857e9cc1902292afcab4ad71a30` |
| installed `vllm/config/parallel.py` | `f012ace89e3fb730a467f729f602679bc145c49f0d10721811c9d818570e7b2b` |

The installed `ParallelConfig` defaults to `ubatch_size=0`, `enable_dbo=False`, and defines `use_ubatching` as `enable_dbo or ubatch_size > 1` (`vllm/config/parallel.py:222-225,595-601`). The repaired tap tests `parallel_config.use_ubatching` and separately rejects DBO (`vllm30_v2_capture_tap_v1.py:47-60`). The fixture now constructs the installed `ParallelConfig()` rather than a synthetic object (`test_vllm30_v2_capture_tap_v1.py:14-35`). Its tests accept default 0 and explicit 1, and reject 2 and DBO. This removes the false rejection reproduced in `reports/vllm30_v2_capture_repair_independent_review.md`, while keeping actual microbatching outside the qualified path.

From the project root, `timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_capture_tap_v1.py -v` returned **17 tests OK**. The same command with `-p test_vllm30_capture_tap_v1.py` returned **6 tests OK**. The randomized internal/native/external request-ID join, opaque-ID mapping, wrong-ID, duplicate-position, selected-score, and uncommitted-token cases remain in the passing V2 suite. The V1 terminal source and HTTP validator remain unchanged. Tests use installed V2 sampler/output classes but fake `AsyncOutput` and request state; they are not live CUDA execution.

## Remaining natural-call gates

The staged worker and output-processor copies have not been shown to load into an isolated PP3 service and API process; `PYTHONPATH` alone does not replace installed modules inside the regular `vllm` package. No module-path/SHA witness, resident QAT base and adapter identity, approved PP-last PID/cgroup/UUID binding, natural complete generation including final stop token, HTTP/native/worker numeric join, or tap overhead result exists. The request registration dictionary still lacks terminal cleanup (`vllm30_v2_capture_tap_v1.py:17-44`), so long-lived K=6 capture needs a lifecycle policy and tests. The parent must separately review an exact isolated import/launch manifest and reconcile any active GPU lease before a bounded natural call. This CPU PASS does not open task #5 K=6, real rank-32 GRPO update, compaction, or the combined 65,536-token qualification.
