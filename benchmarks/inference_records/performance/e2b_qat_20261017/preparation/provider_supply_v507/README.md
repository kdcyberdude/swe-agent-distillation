# Retained caller wall occupancy

The existing V476 first-offered audit establishes that inference began in each
lane. It does not establish continuous request supply during measurement.
CPU507 examines the original120second window using only provider event type,
call ID, client/model/finish timestamps and original rank/lane affinity. Each
provider file is checked against its retention manifest. Parameters, prompts,
tools, code, response bodies and token arrays are discarded and never emitted.

The report measures preflight wall intervals and outstanding provider-call wall
intervals per rank. Preflight includes native tokenization/guard hooks but omits
earlier ADK message construction and budget failures that never log a provider
start. Provider spans include HTTP, queues, model and response handling; they
are not GPU execution or proof of GPU-ready requests. Missing terminals are
censored: zero lower contribution, with an explicit upper contribution to the
window end. Incremental snapshots and episode-to-prior-attempt path renames are
deduplicated by stable rank/lane/call ID, with inconsistent timestamps rejected.

Five CPU regressions check clipping/conservation, simultaneous boundaries,
empty gaps, duplicate events, field projection and conflicting terminals.
The bounded job uses1CPU/2GiB/120seconds with at most400MiB of unique provider
bytes and no GPU/model/grader. It is queued behind the V504 performance barrier
and cannot delay that comparison. It gives no MFU, speedup or quality credit.

CPU507 exits0 after3.97seconds and all five regressions pass.
It verifies1,245provider files/85,028,743bytes across3,014snapshots and deduplicates
14,121calls, with no missing terminals or starts. Aggregate mean preflight is
2.438calls and provider wall occupancy is431.034calls. This is the
older V476 cohort, not V504 and not GPU-ready work. See[closed_audit.json](closed_audit.json).
