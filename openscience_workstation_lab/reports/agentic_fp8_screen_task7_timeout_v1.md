# FP8 first-24 task #7: operational timeout

Canonical task **#7 `fastapi_13786`**, run `AGENTICFP8SCREENCHV207`, ended without a verifier outcome. The original unit invocation was `fa465750c2944a8382a0daa20f1c724c`, MainPID 208977. Preserve this attempt without retry or protocol change.

## Observed outcome and controls

[Wrapper receipt](../experiments/AGENTICFP8SCREENCHV207/receipt.json) records status `failed`, no monitor faults, and completed owned-container cleanup. The task started at 15:02:39.303091 UTC and cleanup finished at 19:02:40.596180 UTC on 2026-09-30: 14401.293089 seconds. Wrapper duration, including server startup, was 14456.513346257 seconds.

The raw error is `TimeoutError('900-second episode deadline')`. The [frozen manifest](../configs/agentic_fp8_screen_channel_v2_07.json) specifies 14400 seconds and the unchanged [screen adapter](../adapters/agentic_fp8_screen_channel_v2.py) assigns that value to TASK4's deadline before execution. The inherited error literal is stale; source, manifest and observed elapsed time establish the actual four-hour episode cap. No cap was changed during the run.

The [saved live diagnosis](../experiments/AGENTICFP8SCREENCHV207/parent_pagemap_tool_diagnosis_v1.json) observed its owned recursive grep reading `/proc/1/task/1/pagemap`. A downstream filename filter did not prevent that file from being opened. Completed model calls stayed at 35 until termination, with zero recorded call errors. This supports an operational tool-wait mechanism; it does not establish a model-kernel hang or an intrinsic FP8 quality effect.

The episode's stored `result.json` remains `running`, with verification null. The original unit is authoritatively terminal: failed/exit-code, MainPID 0, empty cgroup, original invocation retained. There is no observed verifier `false` and no qualified completion.

## Accounting and cleanup

[Parent terminal audit](../experiments/AGENTICFP8SCREENCHV207/parent_terminal_summary_v2.json), SHA-256 `5fb6f45f7a9df703549e66c043c598d70886ca740e40415677841498d06f7e2f`, captures:

- 35 completed calls; 774398 prompt tokens and 45056 completion tokens.
- 6519 telemetry samples, maximum sampled unit swap 0, and GPU memory peaks 18741/19149/21159 MiB.
- No remaining owned containers, no selected GPU compute processes, port 8036 bindable, and the reconciled shared lease clear.
- 14528.334514 seconds reserved through later scheduler reconciliation, or 43585.003542 reserved RTX 4090 GPU-seconds. This is reservation cost; it is not a measurement of GPU computation time or process runtime.

[Parent adjudication](../experiments/AGENTICFP8SCREENCHV207/parent_timeout_adjudication_v1.json), SHA-256 `e99da17e5f2e1f9095329239abc9aae1af442644e8b10733204bf18c7c124ba1`, hash-links the raw receipt, controls, original sources, terminal audit and live diagnosis. It classifies the attempt as `terminal_operational_episode_timeout_without_verifier_outcome`.

The new [parent reporting adapter](../adapters/agentic_screen_parent_audit_v2.py) keeps qualified verifier results and rejected/incomplete attempts separate. Its direct CPU check confirmed that it refuses to write a terminal audit for the live task without a wrapper receipt. Its actual terminal run checked reconciled unit/GPU/Docker/port state and preserved the qualified-outcome rejection. Reporting does not modify the acting protocol or grant a new GPU entry.

## Screen progress and next attempt

Seven first-24 attempts are terminal: six verified resolutions, zero observed verifier failures, and one operational timeout without a verifier outcome. At #7 reconciliation, seventeen tasks were unattempted. Repeat attempts remain 0/240. Historical BF16 controls are unmatched, so this partial screen cannot rank intrinsic quantization quality or throughput.

After #7 adjudication and fresh source/checkpoint/runner-protocol/resource checks, the untouched independently reviewed task **#8 `requests_7505`** was admitted at 19:07:51 UTC as `AGENTICFP8SCREENCHV208`, original invocation `1d7e9daf0ffe4eb8b57319ab1e6d8809`, MainPID 348972. It uses the same 4090 GPUs 2/3/4, port 8036, one Docker slot, 14400-second episode cap and 15000+90-second unit envelope. Its outcome is still pending; sixteen tasks are now unattempted. Each later task needs its own fresh admission and one-shot activation.
