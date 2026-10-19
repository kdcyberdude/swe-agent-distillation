# Interleaved initial actor submissions

This candidate has a pure helper and an opt-in process-local launcher.
No benchmark specification or GPU job selects it, and it has no performance
result. The shared runner file stays intact.

The [historical reuse audit](historical_reuse.json) now confirms that all768
lane metadata and submission positions exactly match the retained V125
transformation on the same frozen task selection. That earlier120s screen
measured16.76–16.81% useful MFU versus19.66–19.74% in V120 and was not promoted.
Reuse that negative evidence: no equivalent GPU comparison is prepared or
queued without new profile evidence justifying a revisit. V125 used the
earlier non-MTP path and240s warmup, so its dynamic trajectories do not establish
a causal order penalty or predict current MTP performance.

The [V253 audit](../mtp_uni_w480_m120_v253/closed_audit.json) observes first
provider offers by128 lanes on ranks0–4 before measurement, but only126 on
rank5. Median first-offer times increase from81.9s on rank0 to357.1s on rank5.
Rank5 later has40.16 active requests on average versus78.54/77.80 on the
other5090s. This does not prove that startup order causes the full difference.

The current host source constructs and submits all lanes for rank0, then
rank1, through rank5. The proposed helper interleaves those already constructed
lanes by sticky replica, preserving their existing order within each replica.
It changes no task metadata, lane count, prompt rotation, sampling, model,
compaction or useful-work accounting.

Seven helper/launcher CPU regressions pass in0.24s. The independent [metadata replay](CPU_audit.json)
executes only the original pure lane-construction prefix on the frozen129-task
selection. All768 lane objects and every per-lane/per-replica sequence remain
identical. First submissions move from indices0/128/256/384/512/640 to0–5.
No actors, thread pool, GPU or model execute in that replay.

The [real-source binding proof](binding_CPU.json) also executes the original
and transformed host campaign with a fake executor that only records
submissions and returns completed futures. No actor runs. It confirms the
same submission change, exact lane metadata/order preservation and unchanged
shared source bytes. The launcher accepts only the recorded one-line
insertion and rejects any additional candidate statement or original-source
drift. The first proof exhausted its two-value fake clock on the summary's
third read; its source/failure remain retained, and the corrected fixture
passes on the same unchanged campaign bytes.

Any integration must preserve the queued V261 profile's frozen sources and
record the exact host change under a new run ID. A real bounded comparison
must include the original wall-time accounting, initial-offer/readiness
evidence, all attempts, power/bandwidth, errors and unchanged accuracy gates.
No wait time may be subtracted to claim an MFU improvement.
