# Native KV admission headroom

The exact installed scheduler already enables full-input admission checking.
Turning it on again would not change this control. Its separate KV admission
`--watermark` defaults to0.0 and is constrained to[0,1); this is the scheduler
headroom setting, distinct from generated-text watermarking.

The captured CLI forwards that value to `SchedulerConfig`, and the scheduler
passes it to `KVCacheManager`. The manager converts the fraction to an integer
number of pool blocks. For waiting or preempted requests, when other requests
are already scheduled, it requires the allocation plus that headroom to fit.
Running requests can consume the headroom. The first scheduled request is
exempt, and existing asynchronous-load reservations remain separate.

The [CPU proof](CPU_admission_proof.json) executes the exact native allocator
method on nine symbolic block-count cases. It checks waiting/preempted rejection,
running and first-request exemptions, the zero-watermark control, equality at the
admission boundary, full-input versus chunk-only admission and preservation of
other in-flight reservations. Native defaults and CLI/config wiring are checked
against the captured source. This is control-flow evidence with a fake block
coordinator, not real hybrid-group allocation, GPU memory or performance proof.

The full-input check considers the current known sequence, without reserving
all future generated tokens. A nonzero admission watermark can therefore be a
candidate for reducing the observed late preemptions without dropping actor
lanes or changing model arithmetic, but it is not a hard KV-usage ceiling or
a guarantee of zero preemptions. No value or GPU job is selected by this audit.
Current trace findings and actual useful-work/quality gates must drive any
bounded next comparison. Current running/prepared configurations are unchanged.

See [immutable image capture](source_capture.json),
[probe source](../audit_native_admission_v502_cache.py) and the original
[scheduler/manager sources](../native_KV_pool_v555/README.md).
