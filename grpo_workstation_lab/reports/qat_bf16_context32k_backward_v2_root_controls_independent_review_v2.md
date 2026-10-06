# Capacity2 root controls V2 — rejected

P1: `/tmp/root_capacity2_cleanup_v2.py:36` requires receipt source pins to equal the 26-entry launch manifest map. The valid preserved original8 receipt contains those exact 26 entries plus its declared snapshot and matched baseline pins (28 total). Both extra files independently hash correctly.

Actual `cleanup()` invoked with CPU terminal/resource mocks and real original8 artifacts raises `AssertionError` at that exact line, before any Docker/GPU/publication/lease operation. This prevents the mandatory cleanup receipt and subsequent Capacity2 launch. Validate the exact declared runtime map, including only the two manifest-bound supplemental pins.

The unchanged 92-source main checker, archived sources, model stat against the historical full-hash receipt, V2 control/plan bindings and helper2 original actor parsing pass. This rejection grants no readiness, drain, lease or GPU authority and qualifies no measured capacity/backward/policy/training result.

Evidence: `BF16CONTEXT32KBACKWARD2_ROOT_CONTROLS_INDEPENDENT_CPU_REVIEW2/audit_and_reproduction_result_v1.json`; JSON report binds every evidence file and all four exact control hashes. Prior V1 rejection and all original artifacts are preserved.

JSON SHA256: `175ba6237441e3dce4a1be8dbd7f6ad923ee4658eead3811165a027bc353f0de`.
