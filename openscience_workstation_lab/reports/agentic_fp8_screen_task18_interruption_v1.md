# FP8 task #18: host-reset interruption

Observed 2026-10-01 11:20 UTC. Canonical task **#18 `rich_3061`** has an unverified interrupted attempt. It has no wrapper receipt or verifier result; its immutable episode result remains `running`. Do not count this as a verifier pass or false.

[Parent interruption audit](../experiments/AGENTICFP8SCREENCHV218/parent_interruption_summary_v1.json) preserves the original invocation `c384bc274ed341a5b9bcd8138ce2f58d`, PID689538/start5856532, launch/admission/source snapshot, partial result, raw call/telemetry files and original-boot journal. The original boot was `8c8dcadc511f41a99198ed2adc1e99b9`; multiple subsequent boots are recorded. Host-reset cause is unestablished.

The last live telemetry is **04:12:58.520592 UTC**, 4362.896 sampled elapsed seconds. It recorded zero unit swap; 32 model calls completed with zero call errors. The next boot's first user-journal entry is 04:41:32 UTC. Exact stop time is unknown; later scheduler reconciliation is not runtime. Current post-reboot `ExecMainStatus=0` does not describe the vanished original process.

The parent verified the original process/cgroup absent, selected GPUs/Docker clear and port8036 bindable, then reconciled the stale lease. The scheduler's generic completed-experiment entry is cleanup bookkeeping; the scientific classification remains **host-reset interruption without verification**. Raw files and the failed attempt remain unchanged. No FP8 retry or #19 was launched.

Screen accounting is sixteen qualified results (twelve true/four false), one earlier timeout without verifier, this one host-reset interruption, six unattempted tasks and zero repeats of 240. Historical BF16 controls remain unmatched. The user directs reviewed ReSum CUDA/policy parity/32k training validation to take priority over further screening.
