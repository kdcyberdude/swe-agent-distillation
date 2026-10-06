# V2 capture default microbatching guard: CPU addendum

**Trigger:** the independent rereview at `reports/vllm30_v2_capture_repair_independent_review.md` reproduced a false rejection of ordinary installed vLLM 0.30 `ParallelConfig()` with `ubatch_size=0`. No GPU, Docker, service, installed package, staged worker, or old V1 hook was changed.

## Repair and evidence

| Artifact | SHA256 |
| --- | --- |
| `adapters/vllm30_v2_capture_tap_v1.py` | `c4c28bf740a62a68f3e3c309d111ba3eb5b90f736634a3d7b89da33b51a47057` |
| `tests/test_vllm30_v2_capture_tap_v1.py` | `e3950ba90a4856a1d1b731ce6e5b9d36da9a6a54d0dc02a06bec5287b55151b8` |
| unchanged V2 source renderer | `f12b7924e3789ef7390ac83e1d39f04e0eda7857e9cc1902292afcab4ad71a30` |
| installed `vllm/config/parallel.py` | `f012ace89e3fb730a467f729f602679bc145c49f0d10721811c9d818570e7b2b` |

Installed `ParallelConfig` defines `ubatch_size=0` and `enable_dbo=False` by default (`vllm/config/parallel.py:222-225`). Its `use_ubatching` property returns `enable_dbo or ubatch_size > 1` (lines 595-598). The V2 tap now checks `parallel_config.use_ubatching` in place of `ubatch_size != 1`, while retaining the explicit DBO and `batch_sharder` guards. The test fixture uses the actual installed `ParallelConfig()` instead of a synthetic configuration. It verifies default 0 and explicit 1 produce a worker receipt, while 2 and DBO are rejected. The prior internal/native/external ID-join and sampler-row tests remain in the same suite.

`timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_capture_tap_v1.py -v` exited 0 with **17 tests OK**. These are CPU fixtures; they do not attest a live V2 service or natural call.

## Remaining gates

The exact new bytes need independent review before an isolated service is admitted. The current V2 request registration dictionary lacks terminal cleanup; receipt coverage, PID/cgroup/UUID identity, patched-import activation, resident QAT weights and adapter version, final-token/score parity, tap overhead, compactor calls, and target 65,536-token combined call remain untested live. The #5 K=6 rollout and optimizer are still closed.
