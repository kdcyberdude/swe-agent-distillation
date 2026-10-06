# Live sampler density capture v1: terminal repair CPU rereview

**Verdict:** PASS for the exact prior `finish_reason` blocker. `finish_call` now accepts only `stop` and `length` as clean completions and rejects `abort`, `error`, `repetition`, missing and unknown reasons. This does not qualify a live worker hook, complete rollout, behavior-density provenance or optimizer admission.

## Reviewed bytes

| File | SHA256 |
| --- | --- |
| `adapters/live_sampler_density_capture_v1.py` | `41269a3e2c4b2e4c4a0c763424337137fbc4ac0dd46ab206f3a96ece7d7430c4` |
| `tests/test_live_sampler_density_capture_v1.py` | `e62e443e1b597eba76d91b988add0c89aedc464fb3c23541ad965494bc14ddfd` |
| `reports/live_sampler_density_capture_cpu_v1.md` | `6432eff37976f0ee23091ae659ae15e57ddf77f1ecad0166f1adc28163ca761f` |

Commands run from `/home/kd/Desktop/proj/gemma_swe`:

```text
sha256sum grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py grpo_workstation_lab/tests/test_live_sampler_density_capture_v1.py grpo_workstation_lab/reports/live_sampler_density_capture_cpu_v1.md
sed -n '42,78p' benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/engine/__init__.py
rg -n -C 2 'FINISH_REASON_STRINGS' benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/engine/__init__.py
timeout 90s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p 'test_live_sampler_density_capture_v1.py' -v
```

Installed vLLM 0.30 defines `FINISH_REASON_STRINGS = ("stop", "length", "abort", "error", "repetition")` in `vllm/v1/engine/__init__.py:35`; its `FinishReason` enum maps these values at lines 47–69. The repaired adapter checks the supplied final reason against exactly `("stop", "length")` at `adapters/live_sampler_density_capture_v1.py:112-117`, before returning `complete_neutral_density`. The new test exercises both accepted reasons and all three unclean native reasons plus `bogus`; all **7 focused CPU tests passed** in 2.238 seconds.

The helper still relies on a future live caller to supply the true native final reason, independently bound request/row/token/score sequence, complete final cumulative IDs, and usage. A group controller must record rejected and absent calls as failed attempts, rather than excluding them from the six-attempt denominator. The current CPU fixtures do not establish those live properties. The original independent review's other provenance and 32,768-input plus 32,768-output gates remain open.

No implementation, frozen `LEARNERSUFFIXV1` artifact, GPU, Docker, service or shared state was changed by this rereview.
