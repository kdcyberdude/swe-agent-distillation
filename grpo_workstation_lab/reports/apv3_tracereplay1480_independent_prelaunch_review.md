# APV3TRACEREPLAY1480 independent CPU prelaunch review

**Verdict on the frozen initial package: FAIL; do not admit its GPU lease.** The narrow trace and source mechanism is credible, but the actor publishes `result.json` before its JSON is complete. The monitor can observe that intermediate file, reject it as an invalid terminal result, and stop an otherwise healthy exact unit. This is a correctness and resource-waste risk for the only permitted 148-step attempt.

## Exact reviewed bytes and CPU evidence

| Artifact | SHA256 |
| --- | --- |
| `adapters/apv3_tracereplay1480.py` | `ed9a982a7680f37f0b7bd519b7ee647b3d94e229bed52e1c8569365c28df835e` |
| `orchestration/apv3_tracereplay1480_monitor.py` | `e51457234791c46aba7306488d7c5bf10dc245bd0e14edfe7f83b09edb411491` |
| `experiments/APV3TRACEREPLAY1480/manifest.json` | `1962a0c39994e4a88366a15a850f81b0dac2cd6d2190930279682b848436cf5a` |
| `experiments/APV3TRACEREPLAY1480/external_controls_plan.json` | `a454ce835eeb18a22af50a332d1d9eb16a27d48c7b378dce1fe817625068b126` |
| `tests/test_apv3_tracereplay1480.py` | `c74ac388d19e88c3650b2b4783b74f3a479cd043336e360cdbae3d5e62677f73` |
| `reports/apv3_tracereplay1480_cpu_prelaunch.md` | `2ab9733f5be8b7f5bd17aada728cba640041baf779d6a5c6fcdfaf6ddd6a2932` |

I independently ran `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_tracereplay1480.py` (**4 passed**) and `/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_tracereplay1480_monitor.py --preflight` (`ready`). I recomputed all **26** manifest source hashes; none differ. The artifact root contains only the frozen manifest and control plan, with no run result or prior launch. No GPU, Docker, HTTP, or service action was performed by this reviewer.

The frozen capture independently yields 1,302 prompt IDs with digest `73ac79a2…`, 148 replay IDs with digest `f0cd7b07…`, and 1,450 combined IDs with digest `8609fe4b…`; ID 3927 is replay index 147, absolute token position 1449, archived selected score `−1.715817928314209`. The exact 148 archived selected scores have compact-JSON digest `c145bd1a4c99a30fde54c8fdb17cd8b2b720de4504ff4b955287b47693c14ed0`. The actor demands all 148 output IDs and all 148 finite selected-score rows before computing signed and absolute per-index gaps, first index and count above 0.01 nat, mean/max gap, and target gap. The 0.01-nat rule is for localization only; it does not change the frozen full v3 parity gate.

Installed pinned vLLM source applies trace replay to the sampled ID **before** `compute_topk_scores` while keeping raw logits for `raw_logprobs` (`vllm/v1/worker/gpu/sample/sampler.py`, `trace_replay.py`). Its input processor caps `max_tokens` to the 148-ID trace, sets `ignore_eos=True`, and clears stop tokens; the actor requests 148 tokens, which includes the target. Installed config requires Model Runner V2 when `enable_trace_replay=True`; runtime requires the V2 log marker before request. ONEGEN1470 observed V2 under the prior engine configuration, but Gemma4/PP3 replay activation and numerical behavior remain untested locally. Forced trace is a model-conditional scoring diagnostic, **not** the original natural behavior policy.

The command and controls are internally matched: one zero-adapter QAT PP3/TP1 request on physical GPU 0/1/5 UUIDs, LoRA serving enabled at rank 32 with no adapter request, no Docker or HTTP, hard 900-second unit limit, zero swap, 2,048-MiB per-card physical reserve, 5-second telemetry, a separate exact monitor, source/invocation/worker cgroup binding, and 2,700 maximum reserved RTX5090 GPU-seconds. The frozen monitor stops a request after 120 seconds with no phase marker. Since `LLM.generate` is blocking, this may terminate a healthy 148-step decode; it must be reported as a bounded test outcome, not interpreted as model failure. The prior single-step run does not prove that 148 steps fit this watchdog.

## Launch blocker and exact repair gate

`atomic_new_json()` in the frozen actor uses `Path.open('x')`, then `json.dump`, then `fsync`. `result.json` therefore exists while incomplete. `Monitor.tick()` tests existence and calls `valid_result()` on the next 5-second tick. An incomplete JSON returns false and triggers `result_missing_or_invalid_worker_binding`, stopping the unit. `first_error.json` has the same incomplete-publication window, weakening failure provenance. The existing four tests write a complete result before invoking the monitor and do not exercise concurrent reader timing.

Require a **versioned, freshly hashed package** that writes each terminal receipt to a private, exclusive temporary file, flushes/fsyncs it, publishes complete bytes without overwriting any existing receipt, and fsyncs the directory. A concurrent reader test must show no public file before completion and one valid complete file after publication; a duplicate-publication test must fail closed. Re-run the four existing tests, the new tests, source pins, system Python monitor preflight, and frozen command/lease/control review. Only then can the parent consider one fresh GPU admission after reconciling resources. Neither a repaired CPU package nor a GPU result alone establishes full v3 action parity, adapter synchronization, GRPO, or 65,536-token support.
