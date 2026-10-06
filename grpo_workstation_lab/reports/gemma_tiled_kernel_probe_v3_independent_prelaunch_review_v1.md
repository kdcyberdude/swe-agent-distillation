# Kernel3 FP32-work independent prelaunch review

**Decision: rejected. One P1 finding; approval is withheld.**

Completed 2026-10-01T11:44:51.040256+00:00. Candidate SHA256 `5efeb1534041436bcc55a271f69979e51282b005934b83dd96c6cf94bb7e6476`; control SHA256 `4fac85420e60374189ac0aa04c0cb952d4098c8209233a0ee149160843b9eb6a`. All 17 live/candidate archive pins and unchanged original 12 live/parent archive pins match before and after CPU checks. Mutable and frozen candidates are identical; no kernel3 admission or GPU attempt exists. All source maps and evidence hashes are in the [machine review](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/gemma_tiled_kernel_probe_v3_independent_prelaunch_review_v1.json), SHA256 `d32d8dc3f3e45ef93545a312f1928893193ed1306c7a7141de1ea97d4db095b4`.

## Finding

| Severity | Location (file:line) | Finding |
| --- | --- | --- |
| P1 | `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v3.py:58` | The cloned ownership routine still invokes inherited helpers whose globals select kernel2's service and command, so kernel3 cannot pass its original-unit handshake. |

The globals-copy loop retains `controls.unit_fields` and `controls.process_identity` as the original function objects. Cloning `owned_lease` changes its globals dictionary but does not change those callees' dictionaries. The [independent helper reproduction](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL3/independent_prelaunch_review_v1/binding_and_helper_faults_stdout.txt) records the actual requested service as `grpo-lab-gemmatiledkernel2.service` while the intended service is kernel3. It also invokes the actual inherited process helper with a correct v3 cgroup/cmdline in a temporary proc tree; the helper raises `Main process command differs` because it expects `gemma_tiled_kernel_probe_v2.py`.

The parent transaction calls the same inherited unit helper after starting the new service. It therefore reads the old failed kernel2 unit and cannot publish a valid kernel3 original identity; the worker has the same broken path. Rebind all helpers that carry changed unit/command constants and test the actual new routes in a separately versioned package. Preserve this rejected candidate and previous failure artifacts. No GPU attempt was needed to reproduce the defect.

## Other inspected checks and limits

The new arithmetic converts unrepeated KV to FP32 once outside the tiles, converts per-tile queries to FP32 and casts each output back to the original query dtype. Original 1024-query chunks, global causal/sliding offsets, checkpointing, geometry/mask/dropout guards and output layout remain. The GPU probe's bytecode/constants are unchanged except the new backend import name; its CPU seeds, raw Q/K/V/upstream, native BF16 forced-math reference, cases, raw exports, dispatch and scientific numerical gates are unchanged. The original kernel2 failure summary link remains hash-bound.

Four focused CPU tests pass in 0.301 seconds, including four dtype/window algorithm subcases. Additional independent checks accept a fabricated exact v3 review and reject all 11 mutations covering review decision/marker/run ID/candidate/control/source map plus source/precision/output dtype/gate/failure provenance. The exact worker dry run passes. These checks exercise actual routing but use synthetic reviews, temporary proc state and CPU math substitution. They do not qualify native efficient CUDA, the native BF16 GPU comparison or model numerics.

[Exact command results](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL3/independent_prelaunch_review_v1/checks_command_results.json) preserve complete stdout. No code, old artifact, unit, lease or GPU was changed or launched by the reviewer. FP32 work increases memory, so actual efficient support, numerical results and memory fit remain unqualified. No full-model/policy parity, target backward/context, genuine K6, optimizer or distributed resume evidence follows.
