# Capacity2 root launcher V4 — conditional approval

`APPROVED_BF16_CONTEXT32K_BACKWARD_V2_ROOT_LAUNCH_V4` binds the exact launcher/plan and original V3 review, readiness and cleanup hashes in the JSON. Main92 source checks and the complete postlaunch owner/effective-cap body are unchanged.

V4 requires `MemTotal - 32 >= 201`, `MemAvailable >= 201`, and `MemTotal - MemAvailable <= 32` (GiB). Existing nonavailable host memory consumes one32GiB total reserve; fresh available memory covers201GiB main+support caps. All15 actual-launcher CPU cases pass: exact boundaries accept; 1KiB boundary violations and the saved precleanup memory sample reject; review/ready bindings, invocation, foreign lease and cap faults reject. Runtime commands were mocked; own temporary files only.

Approval remains conditional on original natural completion, unchanged cleanup3 with exact actors/source/PID-bound leases/all6 resources clear, and fresh postcleanup memory/source/model/stat/UUID/headroom/resource admission. Saved memory is not postcleanup admission or a memory-fit guarantee. Main owner publication precedes telemetry and must arrive within the worker30s pre-CUDA wait. Main16CPU200GiBzeroSwap3600+90 plus telemetry1CPU1GiBzeroSwap3690+90 remain fixed. One synthetic32768 backward attempt, no optimizer or retry.

No reviewer runtime authority or actual capacity/policy/training/quality qualification follows. Original ready3, prior rejections and numerical failure remain unchanged.

JSON SHA256: `bcc0fc6e7c8403f295abbdffd96ac34cc642fd944e1fa66ca015500cd36f78de`.
